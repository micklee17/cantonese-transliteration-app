import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'local_cantonese_model_runner.dart';
import 't5gemma2_bpe_tokenizer.dart';
import 'v2_2_deterministic_rules.dart';

/// Resolved on-device paths for the V2.2 offline ONNX engine.
class LocalModelFiles {
  const LocalModelFiles({
    required this.encoderPath,
    required this.decoderPath,
    required this.tokenizerPath,
    required this.sourceLabel,
  });

  final String encoderPath;
  final String decoderPath;
  final String tokenizerPath;
  final String sourceLabel;
}

/// Masks candidate logits in-place so no [ngramSize]-gram in [sequence] can be
/// repeated, mirroring `apply_no_repeat_ngram_mask` in `v2_2_utils.py`.
void applyNoRepeatNgramMask(
  List<double> logits,
  List<int> sequence,
  int ngramSize,
) {
  if (ngramSize <= 1 || sequence.length < ngramSize - 1) {
    return;
  }
  final prefixLen = ngramSize - 1;
  final tailStart = sequence.length - prefixLen;
  final limit = sequence.length - ngramSize + 1;

  for (var i = 0; i < limit; i++) {
    var matches = true;
    for (var j = 0; j < prefixLen; j++) {
      if (sequence[i + j] != sequence[tailStart + j]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      final bannedId = sequence[i + prefixLen];
      if (bannedId >= 0 && bannedId < logits.length) {
        logits[bannedId] = -1e9;
      }
    }
  }
}

/// Computes the dynamic autoregressive decoding budget:
/// `min(64, (inputRunes * 1.5).ceil() + 6)` (clamped to at least 8 tokens).
int computeMaxNewTokens(String input) {
  final runeLen = input.runes.length;
  return math.min(64, math.max(8, (runeLen * 1.5).ceil() + 6));
}

/// Persistent background Isolate ONNX Runtime runner for V2.2 `T5Gemma-2-270m`
/// INT4 encoder/decoder KV-cache inference.
class OnnxT5Gemma2ModelRunner implements StatefulLocalModelRunner {
  OnnxT5Gemma2ModelRunner({
    required this.modelFiles,
    this.intraOpNumThreads = 4,
    this.interOpNumThreads = 1,
    V22DeterministicRules? rules,
  }) : _rules = rules ?? V22DeterministicRules.defaults() {
    _startWorker();
  }

  final LocalModelFiles modelFiles;
  final int intraOpNumThreads;
  final int interOpNumThreads;
  final V22DeterministicRules _rules;

  LocalModelStatus _currentStatus = LocalModelStatus.loading;
  final StreamController<LocalModelStatus> _statusController =
      StreamController<LocalModelStatus>.broadcast();
  String? _lastError;

  Isolate? _isolate;
  ReceivePort? _mainReceivePort;
  SendPort? _workerSendPort;
  final Completer<void> _initCompleter = Completer<void>();
  final Map<int, Completer<_WorkerInferReply>> _pendingRequests =
      <int, Completer<_WorkerInferReply>>{};
  Completer<void>? _disposeCompleter;
  Future<void> _serialQueue = Future<void>.value();
  int _nextRequestId = 1;
  bool _disposed = false;

  @override
  LocalModelStatus get currentStatus => _currentStatus;

  @override
  Stream<LocalModelStatus> get statusStream => _statusController.stream;

  @override
  String? get lastError => _lastError;

  void _setStatus(LocalModelStatus next) {
    if (_disposed || _currentStatus == next) return;
    _currentStatus = next;
    if (!_statusController.isClosed) {
      _statusController.add(next);
    }
  }

  /// Waits for background session initialization to complete (or fail).
  Future<void> waitUntilReady() => _initCompleter.future;

  Future<void> _startWorker() async {
    final receivePort = ReceivePort();
    _mainReceivePort = receivePort;
    receivePort.listen(_handleWorkerMessage);

    try {
      final token = RootIsolateToken.instance;
      _isolate = await Isolate.spawn<_WorkerBootstrap>(
        _onnxWorkerEntry,
        _WorkerBootstrap(
          mainSendPort: receivePort.sendPort,
          rootIsolateToken: token,
          encoderPath: modelFiles.encoderPath,
          decoderPath: modelFiles.decoderPath,
          tokenizerPath: modelFiles.tokenizerPath,
          intraOpNumThreads: intraOpNumThreads,
          interOpNumThreads: interOpNumThreads,
          noRepeatNgramSize: _rules.noRepeatNgramSize,
          maxSrcTokens: _rules.maxSrcTokens,
          bosId: _rules.bosTokenId,
          eosId: _rules.eosTokenId,
        ),
        debugName: 't5gemma2-onnx-worker',
      );
    } catch (e, st) {
      debugPrint('[L2-ONNX] Failed to spawn worker isolate: $e\n$st');
      _lastError = e.toString();
      _setStatus(LocalModelStatus.error);
      if (!_initCompleter.isCompleted) {
        _initCompleter.complete();
      }
    }
  }

  void _handleWorkerMessage(dynamic message) {
    if (message is! Map<dynamic, dynamic>) return;
    final type = message['type'] as String?;
    switch (type) {
      case 'ready':
        _workerSendPort = message['sendPort'] as SendPort?;
        if (!_disposed) {
          _setStatus(LocalModelStatus.ready);
          debugPrint(
            '[L2-ONNX] Worker ready (source=${modelFiles.sourceLabel}, '
            'threads=$intraOpNumThreads)',
          );
        }
        if (!_initCompleter.isCompleted) {
          _initCompleter.complete();
        }
      case 'init_error':
        _lastError = message['error'] as String?;
        debugPrint('[L2-ONNX] Worker initialization error: $_lastError');
        _setStatus(LocalModelStatus.error);
        if (!_initCompleter.isCompleted) {
          _initCompleter.complete();
        }
      case 'result':
        final reqId = message['id'] as int?;
        final completer = reqId != null ? _pendingRequests.remove(reqId) : null;
        completer?.complete(
          _WorkerInferReply(
            text: message['text'] as String?,
            tokens: (message['tokens'] as num?)?.toInt() ?? 0,
            ttftMs: (message['ttftMs'] as num?)?.toDouble() ?? 0.0,
            totalMs: (message['totalMs'] as num?)?.toDouble() ?? 0.0,
            error: message['error'] as String?,
          ),
        );
      case 'disposed':
        final disposeCompleter = _disposeCompleter;
        if (disposeCompleter != null && !disposeCompleter.isCompleted) {
          disposeCompleter.complete();
        }
    }
  }

  @override
  Future<String?> rewrite(String input) {
    if (_disposed || input.trim().isEmpty) {
      return Future<String?>.value(null);
    }
    if (_currentStatus != LocalModelStatus.ready || _workerSendPort == null) {
      return Future<String?>.value(null);
    }

    // Serialize inference requests on the single persistent session without
    // losing ordering or overlapping native KV-cache state.
    final completer = Completer<String?>();
    _serialQueue = _serialQueue.then((_) async {
      try {
        final result = await _dispatchRewrite(input);
        completer.complete(result);
      } catch (e) {
        completer.complete(null);
      }
    });
    return completer.future;
  }

  Future<String?> _dispatchRewrite(String input) async {
    if (_disposed || _currentStatus != LocalModelStatus.ready) {
      return null;
    }
    final sendPort = _workerSendPort;
    if (sendPort == null) return null;

    final reqId = _nextRequestId++;
    final replyCompleter = Completer<_WorkerInferReply>();
    _pendingRequests[reqId] = replyCompleter;

    sendPort.send(<String, Object?>{
      'type': 'infer',
      'id': reqId,
      'input': input,
    });

    final reply = await replyCompleter.future;
    if (reply.error != null) {
      debugPrint('[L2-ONNX] Inference error: ${reply.error}');
      return null;
    }

    debugPrint(
      '[L2-ONNX] len=${input.runes.length}->${reply.text?.runes.length ?? 0} '
      'toks=${reply.tokens} ttft=${reply.ttftMs.toStringAsFixed(1)}ms '
      'total=${reply.totalMs.toStringAsFixed(1)}ms',
    );
    return reply.text;
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;

    for (final pending in _pendingRequests.values) {
      if (!pending.isCompleted) {
        pending.complete(const _WorkerInferReply(text: null));
      }
    }
    _pendingRequests.clear();

    final sendPort = _workerSendPort;
    if (sendPort != null) {
      final completer = Completer<void>();
      _disposeCompleter = completer;
      sendPort.send(const <String, Object?>{'type': 'dispose'});
      await completer.future.timeout(
        const Duration(seconds: 2),
        onTimeout: () {},
      );
    }

    _isolate?.kill(priority: Isolate.immediate);
    _isolate = null;
    _mainReceivePort?.close();
    _mainReceivePort = null;
    _workerSendPort = null;
    await _statusController.close();
  }
}

class _WorkerBootstrap {
  const _WorkerBootstrap({
    required this.mainSendPort,
    required this.rootIsolateToken,
    required this.encoderPath,
    required this.decoderPath,
    required this.tokenizerPath,
    required this.intraOpNumThreads,
    required this.interOpNumThreads,
    required this.noRepeatNgramSize,
    required this.maxSrcTokens,
    required this.bosId,
    required this.eosId,
  });

  final SendPort mainSendPort;
  final RootIsolateToken? rootIsolateToken;
  final String encoderPath;
  final String decoderPath;
  final String tokenizerPath;
  final int intraOpNumThreads;
  final int interOpNumThreads;
  final int noRepeatNgramSize;
  final int maxSrcTokens;
  final int bosId;
  final int eosId;
}

class _WorkerInferReply {
  const _WorkerInferReply({
    required this.text,
    this.tokens = 0,
    this.ttftMs = 0.0,
    this.totalMs = 0.0,
    this.error,
  });

  final String? text;
  final int tokens;
  final double ttftMs;
  final double totalMs;
  final String? error;
}

Future<void> _onnxWorkerEntry(_WorkerBootstrap config) async {
  final token = config.rootIsolateToken;
  if (token != null) {
    BackgroundIsolateBinaryMessenger.ensureInitialized(token);
  }

  final workerReceive = ReceivePort();
  OrtSession? encSession;
  OrtSession? decSession;

  try {
    final tokJson = await File(config.tokenizerPath).readAsString();
    final tokenizer = T5Gemma2BpeTokenizer.fromJsonString(tokJson);

    final ort = OnnxRuntime();
    final sessionOptions = OrtSessionOptions(
      intraOpNumThreads: config.intraOpNumThreads,
      interOpNumThreads: config.interOpNumThreads,
      providers: const <OrtProvider>[OrtProvider.CPU],
    );

    encSession = await ort.createSession(
      config.encoderPath,
      options: sessionOptions,
    );
    decSession = await ort.createSession(
      config.decoderPath,
      options: sessionOptions,
    );

    final engine = _OnnxInferenceEngine(
      tokenizer: tokenizer,
      encoderSession: encSession,
      decoderSession: decSession,
      noRepeatNgramSize: config.noRepeatNgramSize,
      maxSrcTokens: config.maxSrcTokens,
      bosId: config.bosId,
      eosId: config.eosId,
    );

    config.mainSendPort.send(<String, Object?>{
      'type': 'ready',
      'sendPort': workerReceive.sendPort,
    });

    await for (final dynamic msg in workerReceive) {
      if (msg is! Map<dynamic, dynamic>) continue;
      final type = msg['type'] as String?;
      if (type == 'dispose') {
        break;
      }
      if (type == 'infer') {
        final reqId = msg['id'] as int;
        final input = msg['input'] as String? ?? '';
        try {
          final outcome = await engine.infer(input);
          config.mainSendPort.send(<String, Object?>{
            'type': 'result',
            'id': reqId,
            'text': outcome.text,
            'tokens': outcome.tokens,
            'ttftMs': outcome.ttftMs,
            'totalMs': outcome.totalMs,
          });
        } catch (e) {
          config.mainSendPort.send(<String, Object?>{
            'type': 'result',
            'id': reqId,
            'text': null,
            'error': e.toString(),
          });
        }
      }
    }
  } catch (e) {
    config.mainSendPort.send(<String, Object?>{
      'type': 'init_error',
      'error': e.toString(),
    });
  } finally {
    await encSession?.close();
    await decSession?.close();
    workerReceive.close();
    config.mainSendPort.send(const <String, Object?>{'type': 'disposed'});
  }
}

class _OnnxInferenceEngine {
  _OnnxInferenceEngine({
    required this.tokenizer,
    required this.encoderSession,
    required this.decoderSession,
    required this.noRepeatNgramSize,
    required this.maxSrcTokens,
    required this.bosId,
    required this.eosId,
  });

  static const int numLayers = 18;
  static const int headDim = 256;

  final T5Gemma2BpeTokenizer tokenizer;
  final OrtSession encoderSession;
  final OrtSession decoderSession;
  final int noRepeatNgramSize;
  final int maxSrcTokens;
  final int bosId;
  final int eosId;

  Future<_WorkerInferReply> infer(String src) async {
    var ids = tokenizer.encode(src, addSpecialTokens: true);
    if (ids.length > maxSrcTokens) {
      ids = ids.sublist(0, maxSrcTokens);
    }
    final seqLen = ids.length;
    final maxNewTokens = computeMaxNewTokens(src);

    final stopwatch = Stopwatch()..start();

    OrtValue? inputIdsTensor;
    OrtValue? attnMaskTensor;
    OrtValue? emptyKv;
    Map<String, OrtValue> crossKvs = const <String, OrtValue>{};
    Map<String, OrtValue> pastSelfKvs = <String, OrtValue>{};

    Future<void> safeDisposeValue(OrtValue? val) async {
      if (val != null) {
        await val.dispose();
      }
    }

    try {
      inputIdsTensor = await OrtValue.fromList(
        Int64List.fromList(ids),
        <int>[1, seqLen],
      );
      attnMaskTensor = await OrtValue.fromList(
        Int64List.fromList(List<int>.filled(seqLen, 1)),
        <int>[1, seqLen],
      );

      // 1. Single-pass encoder run -> 18 layers of cross_k / cross_v.
      final encOutputs = await encoderSession.run(<String, OrtValue>{
        'input_ids': inputIdsTensor,
        'attention_mask': attnMaskTensor,
      });
      crossKvs = encOutputs;

      // 2. Initialize empty step-0 self-KV tensor ([1, 1, 0, 256]).
      emptyKv = await OrtValue.fromList(
        Float32List(0),
        const <int>[1, 1, 0, headDim],
      );
      for (var i = 0; i < numLayers; i++) {
        pastSelfKvs['past_self_k_$i'] = emptyKv;
        pastSelfKvs['past_self_v_$i'] = emptyKv;
      }

      var curToken = bosId;
      final fullSeq = <int>[bosId];
      final generated = <int>[];
      double? ttftMs;

      // 3. Branch-free 2-file KV-cache autoregressive decode loop.
      for (var step = 0; step < maxNewTokens; step++) {
        final curIdsTensor = await OrtValue.fromList(
          Int64List.fromList(<int>[curToken]),
          const <int>[1, 1],
        );
        final posIdsTensor = await OrtValue.fromList(
          Int64List.fromList(<int>[step]),
          const <int>[1, 1],
        );

        Map<String, OrtValue> decOutputs;
        try {
          final feed = <String, OrtValue>{
            'input_ids': curIdsTensor,
            'position_ids': posIdsTensor,
            'encoder_attention_mask': attnMaskTensor,
            ...crossKvs,
            ...pastSelfKvs,
          };
          decOutputs = await decoderSession.run(feed);
        } finally {
          await curIdsTensor.dispose();
          await posIdsTensor.dispose();
        }

        final logitsTensor = decOutputs.remove('logits');
        if (logitsTensor == null) {
          for (final v in decOutputs.values) {
            await v.dispose();
          }
          throw StateError('Decoder output missing logits tensor.');
        }

        final rawLogits = await logitsTensor.asFlattenedList();
        await logitsTensor.dispose();

        final vocabLen = tokenizer.vocabSize;
        final startOffset =
            rawLogits.length > vocabLen ? rawLogits.length - vocabLen : 0;
        final stepLogits = List<double>.generate(
          rawLogits.length - startOffset,
          (idx) => (rawLogits[startOffset + idx] as num).toDouble(),
          growable: false,
        );

        applyNoRepeatNgramMask(stepLogits, fullSeq, noRepeatNgramSize);

        var nextTok = 0;
        var bestScore = double.negativeInfinity;
        for (var i = 0; i < stepLogits.length; i++) {
          final score = stepLogits[i];
          if (score > bestScore) {
            bestScore = score;
            nextTok = i;
          }
        }

        ttftMs ??= stopwatch.elapsedMicroseconds / 1000.0;

        // Release previous step's dynamic self-KV tensors once consumed.
        if (step > 0) {
          for (final prev in pastSelfKvs.values) {
            if (!identical(prev, emptyKv)) {
              await prev.dispose();
            }
          }
          pastSelfKvs = <String, OrtValue>{};
        }

        if (nextTok == eosId) {
          for (final remaining in decOutputs.values) {
            await remaining.dispose();
          }
          break;
        }

        generated.add(nextTok);
        fullSeq.add(nextTok);
        curToken = nextTok;

        if (step == maxNewTokens - 1) {
          for (final remaining in decOutputs.values) {
            await remaining.dispose();
          }
          pastSelfKvs = <String, OrtValue>{};
          break;
        }

        final nextPast = <String, OrtValue>{};
        for (final entry in decOutputs.entries) {
          final name = entry.key;
          if (name.startsWith('present_self_k_')) {
            nextPast[name.replaceFirst('present_self_k_', 'past_self_k_')] =
                entry.value;
          } else if (name.startsWith('present_self_v_')) {
            nextPast[name.replaceFirst('present_self_v_', 'past_self_v_')] =
                entry.value;
          } else {
            await entry.value.dispose();
          }
        }
        pastSelfKvs = nextPast;
      }

      final totalMs = stopwatch.elapsedMicroseconds / 1000.0;
      final decoded =
          tokenizer.decode(generated, skipSpecialTokens: true).trim();
      return _WorkerInferReply(
        text: decoded,
        tokens: generated.length,
        ttftMs: ttftMs ?? totalMs,
        totalMs: totalMs,
      );
    } finally {
      await safeDisposeValue(inputIdsTensor);
      await safeDisposeValue(attnMaskTensor);
      for (final val in pastSelfKvs.values) {
        if (!identical(val, emptyKv)) {
          await val.dispose();
        }
      }
      await safeDisposeValue(emptyKv);
      for (final val in crossKvs.values) {
        await val.dispose();
      }
    }
  }
}
