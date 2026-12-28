import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/engine/hybrid_cantonese_preprocessor.dart';
import '../../core/engine/local_cantonese_model_runner.dart';
import '../../core/engine/transliteration_pipeline.dart';
import '../../core/models/transliteration_mode.dart';
import '../../core/models/transliteration_result.dart';
import '../../services/tts_service.dart';
import '../widgets/ruby_text_view.dart';

/// Minimal translator-style text input screen: clean input surface, compact
/// colloquial toggle with lightweight status indicator, and aligned Ruby
/// pronunciation output with speak & copy actions.
class TextInputScreen extends StatefulWidget {
  const TextInputScreen({
    super.key,
    required this.pipeline,
    required this.ttsService,
    required this.controller,
  });

  final CantoneseTransliterationPipeline pipeline;
  final CantoneseTtsService ttsService;
  final TextEditingController controller;

  @override
  State<TextInputScreen> createState() => _TextInputScreenState();
}

class _TextInputScreenState extends State<TextInputScreen> {
  static const Duration _asyncDebounce = Duration(milliseconds: 280);

  late TransliterationResult _result;
  bool _colloquialModeEnabled = true;
  bool _isInferring = false;
  Timer? _debounceTimer;
  int _asyncRequestId = 0;
  StreamSubscription<LocalModelStatus>? _modelStatusSub;

  @override
  void initState() {
    super.initState();
    _attachModelStatusListener();
    _result = widget.pipeline.transliterateSync(
      widget.controller.text,
      enablePreprocessing: _colloquialModeEnabled,
    );
    widget.controller.addListener(_onTextChanged);
  }

  @override
  void didUpdateWidget(covariant TextInputScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.pipeline != widget.pipeline) {
      _detachModelStatusListener();
      _attachModelStatusListener();
    }
    if (oldWidget.controller != widget.controller) {
      oldWidget.controller.removeListener(_onTextChanged);
      widget.controller.addListener(_onTextChanged);
      _runTransliteration();
    } else if (oldWidget.pipeline != widget.pipeline) {
      _runTransliteration();
    }
  }

  @override
  void dispose() {
    _debounceTimer?.cancel();
    _detachModelStatusListener();
    widget.controller.removeListener(_onTextChanged);
    super.dispose();
  }

  LocalCantoneseModelRunner? get _modelRunner {
    final prep = widget.pipeline.preprocessor;
    if (prep is HybridCantonesePreprocessor) {
      return prep.modelRunner;
    }
    return null;
  }

  void _attachModelStatusListener() {
    final runner = _modelRunner;
    if (runner is StatefulLocalModelRunner) {
      _modelStatusSub = runner.statusStream.listen(_onModelStatusChanged);
    } else {
      _modelStatusSub = null;
    }
  }

  void _detachModelStatusListener() {
    unawaited(_modelStatusSub?.cancel());
    _modelStatusSub = null;
  }

  void _onModelStatusChanged(LocalModelStatus status) {
    if (!mounted) return;
    setState(() {});
    if (status == LocalModelStatus.ready &&
        _colloquialModeEnabled &&
        widget.controller.text.trim().isNotEmpty) {
      _runTransliteration();
    }
  }

  void _onTextChanged() {
    _runTransliteration();
  }

  void _toggleColloquialMode(bool enabled) {
    if (_colloquialModeEnabled == enabled) return;
    widget.ttsService.stop();
    setState(() {
      _colloquialModeEnabled = enabled;
      if (!enabled) {
        _isInferring = false;
      }
    });
    _runTransliteration();
  }

  void _runTransliteration() {
    _debounceTimer?.cancel();
    final requestId = ++_asyncRequestId;
    final text = widget.controller.text;

    // Immediate zero-latency sync pass (L0 guard + L1 cache).
    final syncResult = widget.pipeline.transliterateSync(
      text,
      enablePreprocessing: _colloquialModeEnabled,
    );
    setState(() {
      _result = syncResult;
      _isInferring = false;
    });

    // Debounced async hook for L2 local ONNX inference on cache misses.
    if (_colloquialModeEnabled && text.trim().isNotEmpty) {
      _debounceTimer = Timer(_asyncDebounce, () async {
        if (!mounted ||
            requestId != _asyncRequestId ||
            !_colloquialModeEnabled) {
          return;
        }
        if (_hasReadyNeuralRunner) {
          setState(() {
            _isInferring = true;
          });
        }
        try {
          final asyncResult = await widget.pipeline.transliterate(
            text,
            enablePreprocessing: true,
          );
          if (!mounted ||
              requestId != _asyncRequestId ||
              !_colloquialModeEnabled) {
            return;
          }
          setState(() {
            _isInferring = false;
            if (asyncResult.processedText != _result.processedText) {
              _result = asyncResult;
            }
          });
        } catch (_) {
          if (mounted && requestId == _asyncRequestId) {
            setState(() {
              _isInferring = false;
            });
          }
        }
      });
    }
  }

  bool get _hasReadyNeuralRunner {
    final runner = _modelRunner;
    if (runner == null || runner is NoOpModelRunner) {
      return false;
    }
    if (runner is StatefulLocalModelRunner) {
      return runner.currentStatus == LocalModelStatus.ready;
    }
    return true;
  }

  bool get _isModelLoading {
    final runner = _modelRunner;
    return runner is StatefulLocalModelRunner &&
        runner.currentStatus == LocalModelStatus.loading;
  }

  bool get _hasColloquialRewrite {
    if (!_colloquialModeEnabled) return false;
    final processed = _result.processedText.replaceAll(RegExp(r'\s+'), ' ').trim();
    final source =
        widget.controller.text.replaceAll(RegExp(r'\s+'), ' ').trim();
    return processed.isNotEmpty && processed != source;
  }

  Future<void> _pasteFromClipboard() async {
    final data = await Clipboard.getData(Clipboard.kTextPlain);
    final pasted = data?.text?.trim();
    if (pasted == null || pasted.isEmpty) return;
    widget.controller.text = pasted;
    widget.controller.selection = TextSelection.collapsed(
      offset: pasted.length,
    );
  }

  Future<void> _copyResult() async {
    final textToCopy = _result.formattedCopyText();
    if (textToCopy.trim().isEmpty) return;

    await Clipboard.setData(ClipboardData(text: textToCopy));
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('已複製'),
        duration: Duration(seconds: 1),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;
    final hasInput = widget.controller.text.trim().isNotEmpty;
    final hasPronunciation = _result.formattedPronunciation().isNotEmpty;

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: ListView(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
        children: [
          // Input Surface
          Card(
            elevation: 0,
            color: colorScheme.surface,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(18),
              side: BorderSide(color: colorScheme.outlineVariant),
            ),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 8, 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Expanded(
                        child: TextField(
                          controller: widget.controller,
                          maxLines: 5,
                          minLines: 3,
                          textInputAction: TextInputAction.newline,
                          style: theme.textTheme.titleLarge?.copyWith(
                            fontSize: 20,
                            height: 1.45,
                            fontWeight: FontWeight.w400,
                          ),
                          decoration: const InputDecoration(
                            hintText: '輸入中文',
                            border: InputBorder.none,
                            contentPadding: EdgeInsets.symmetric(vertical: 8),
                          ),
                        ),
                      ),
                      Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          if (hasInput)
                            IconButton(
                              tooltip: '清除',
                              onPressed: () {
                                widget.ttsService.stop();
                                widget.controller.clear();
                              },
                              icon: const Icon(Icons.close_rounded, size: 20),
                              visualDensity: VisualDensity.compact,
                            ),
                          IconButton(
                            tooltip: '貼上',
                            onPressed: _pasteFromClipboard,
                            icon: const Icon(
                              Icons.content_paste_rounded,
                              size: 20,
                            ),
                            visualDensity: VisualDensity.compact,
                          ),
                        ],
                      ),
                    ],
                  ),
                  Divider(
                    height: 1,
                    color: colorScheme.outlineVariant.withValues(alpha: 0.55),
                  ),
                  // Compact single-row colloquial toggle
                  Padding(
                    padding: const EdgeInsets.only(top: 2, right: 4),
                    child: Row(
                      children: [
                        Text(
                          '粵語口語',
                          style: theme.textTheme.bodyMedium?.copyWith(
                            fontWeight: FontWeight.w600,
                            color: colorScheme.onSurface,
                          ),
                        ),
                        const SizedBox(width: 8),
                        if (_isInferring || _isModelLoading)
                          SizedBox(
                            key: const Key('l2_status_loading'),
                            width: 11,
                            height: 11,
                            child: CircularProgressIndicator(
                              strokeWidth: 1.6,
                              color: colorScheme.primary,
                            ),
                          )
                        else if (_hasReadyNeuralRunner)
                          Container(
                            key: const Key('l2_status_ready_dot'),
                            width: 7,
                            height: 7,
                            decoration: const BoxDecoration(
                              color: Color(0xFF16A34A),
                              shape: BoxShape.circle,
                            ),
                          ),
                        const Spacer(),
                        Switch(
                          value: _colloquialModeEnabled,
                          materialTapTargetSize:
                              MaterialTapTargetSize.shrinkWrap,
                          onChanged: _toggleColloquialMode,
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),

          if (hasInput) ...[
            const SizedBox(height: 12),

            // Output Surface
            Card(
              elevation: 0,
              color: colorScheme.surface,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(18),
                side: BorderSide(
                  color: hasPronunciation
                      ? colorScheme.primary.withValues(alpha: 0.32)
                      : colorScheme.outlineVariant,
                ),
              ),
              child: Padding(
                padding: const EdgeInsets.fromLTRB(16, 16, 12, 10),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    ValueListenableBuilder<String?>(
                      valueListenable: widget.ttsService.activeText,
                      builder: (context, activeText, _) {
                        return RubyTextView(
                          result: _result,
                          mode: TransliterationMode.mandarinPinyin,
                          highlightedText: activeText,
                          onPhraseTap: widget.ttsService.speak,
                        );
                      },
                    ),
                    if (_hasColloquialRewrite) ...[
                      const SizedBox(height: 10),
                      Text(
                        _result.processedText,
                        key: const Key('colloquial_rewrite_text'),
                        style: theme.textTheme.bodyMedium?.copyWith(
                          color: colorScheme.onSurfaceVariant,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                    if (hasPronunciation) ...[
                      const SizedBox(height: 10),
                      SelectableText(
                        _result.formattedPronunciation(),
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFamily: 'monospace',
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                          color: colorScheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.end,
                        children: [
                          ValueListenableBuilder<String?>(
                            valueListenable: widget.ttsService.activeText,
                            builder: (context, activeText, _) {
                              final fullText = _result.processedText.trim();
                              final isSpeakingFull = activeText == fullText;
                              return IconButton(
                                tooltip: isSpeakingFull ? '停止' : '朗讀',
                                onPressed: () =>
                                    widget.ttsService.speak(fullText),
                                icon: Icon(
                                  isSpeakingFull
                                      ? Icons.stop_rounded
                                      : Icons.volume_up_rounded,
                                  color: colorScheme.primary,
                                ),
                              );
                            },
                          ),
                          IconButton(
                            tooltip: '複製',
                            onPressed: _copyResult,
                            icon: const Icon(Icons.copy_rounded, size: 20),
                          ),
                        ],
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
