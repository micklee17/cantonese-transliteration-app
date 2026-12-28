import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/engine/transliteration_pipeline.dart';
import '../../core/models/transliteration_mode.dart';
import '../../services/ocr_service.dart';
import '../../services/tts_service.dart';
import '../widgets/ocr_overlay_layer.dart';
import '../widgets/ruby_text_view.dart';

/// Minimal full-viewport camera OCR scanning screen.
///
/// Key reliability guarantees:
/// - Serializes CameraX/AVFoundation teardown and initialization across rapid
///   tab switches and app lifecycle transitions via [_cameraLifecycleQueue].
/// - Properly recovers after system permission dialogs and background/resume.
/// - Separates live streaming frames from freeze-frame photo capture with
///   monotonic session generations so stale frames never overwrite results.
class CameraScanScreen extends StatefulWidget {
  const CameraScanScreen({
    super.key,
    required this.pipeline,
    required this.ttsService,
    required this.onSendToInput,
  });

  final CantoneseTransliterationPipeline pipeline;
  final CantoneseTtsService ttsService;
  final ValueChanged<String> onSendToInput;

  @override
  State<CameraScanScreen> createState() => _CameraScanScreenState();
}

class _CameraScanScreenState extends State<CameraScanScreen>
    with WidgetsBindingObserver {
  /// Global FIFO queue serializing native camera teardown and setup across
  /// widget instances so rapid tab switching never interleaves `unbindAll()`
  /// with a new `bindToLifecycle()`.
  static Future<void> _cameraLifecycleQueue = Future<void>.value();

  static Future<T> _enqueueCameraOp<T>(Future<T> Function() op) {
    final completer = Completer<T>();
    _cameraLifecycleQueue = _cameraLifecycleQueue.catchError((_) {}).then((_) async {
      try {
        completer.complete(await op());
      } catch (e, st) {
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  late final CantoneseOcrService _ocrService;

  CameraController? _controller;
  CameraDescription? _cameraDescription;

  bool _initializing = true;
  bool _isStreaming = false;
  bool _isProcessingFrame = false;
  bool _isCapturingFreeze = false;
  bool _isFrozen = false;
  bool _torchEnabled = false;
  bool _isPermissionError = false;
  bool _needsReinitOnResume = false;
  bool _disposed = false;
  String? _errorMessage;

  String? _frozenImagePath;
  OcrScanResult _scanResult = OcrScanResult.empty;
  String? _selectedLineId;
  DateTime _lastProcessedAt = DateTime.fromMillisecondsSinceEpoch(0);

  /// Monotonic counter invalidated on every dispose/pause/init/capture so
  /// stale async operations immediately bail out cleanly.
  int _lifecycleGeneration = 0;

  static const Duration _liveThrottle = Duration(milliseconds: 650);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _ocrService = MlKitChineseOcrService(pipeline: widget.pipeline);
    unawaited(_initializeCamera());
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_disposed) return;

    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      // Do NOT interrupt an active initialization (e.g. Android runtime
      // camera permission dialog causes inactive -> resumed).
      if (_initializing) return;
      if (_controller != null) {
        _needsReinitOnResume = true;
        unawaited(_releaseCamera(updateUi: true));
      }
    } else if (state == AppLifecycleState.resumed) {
      // Recover seamlessly after background/foreground OR returning from
      // OS Settings after granting camera permission.
      if (!_isFrozen &&
          !_initializing &&
          _controller == null &&
          (_needsReinitOnResume || _isPermissionError)) {
        _needsReinitOnResume = false;
        unawaited(_initializeCamera());
      }
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _lifecycleGeneration++;
    WidgetsBinding.instance.removeObserver(this);
    _deleteFrozenFile();
    final controller = _controller;
    _controller = null;
    _isStreaming = false;
    _torchEnabled = false;
    if (controller != null) {
      unawaited(
        _enqueueCameraOp(() => _disposeControllerSafely(controller)),
      );
    }
    unawaited(_ocrService.dispose());
    super.dispose();
  }

  Future<void> _releaseCamera({required bool updateUi}) async {
    _lifecycleGeneration++;
    final controller = _controller;
    _controller = null;
    _isStreaming = false;
    _torchEnabled = false;
    _isProcessingFrame = false;

    if (updateUi && mounted && !_disposed) {
      setState(() {});
    }

    if (controller != null) {
      await _enqueueCameraOp(() => _disposeControllerSafely(controller));
    }
  }

  static Future<void> _disposeControllerSafely(
    CameraController controller,
  ) async {
    try {
      if (controller.value.isInitialized) {
        if (controller.value.isStreamingImages) {
          await controller.stopImageStream();
        }
        if (controller.value.flashMode == FlashMode.torch) {
          try {
            await controller.setFlashMode(FlashMode.off);
          } catch (_) {
            // Ignore devices without torch.
          }
        }
      }
    } catch (e) {
      debugPrint('[Camera] Stream teardown warning: $e');
    }

    try {
      await controller.dispose();
    } catch (e) {
      debugPrint('[Camera] Controller dispose warning: $e');
    }
  }

  Future<void> _initializeCamera() async {
    if (_disposed || !mounted) return;
    final gen = ++_lifecycleGeneration;

    final previousController = _controller;
    _controller = null;
    _isStreaming = false;
    _torchEnabled = false;
    _isProcessingFrame = false;

    setState(() {
      _initializing = true;
      _errorMessage = null;
      _isPermissionError = false;
    });

    await _enqueueCameraOp(() async {
      if (previousController != null) {
        await _disposeControllerSafely(previousController);
      }
      if (_disposed || gen != _lifecycleGeneration) return;

      CameraController? createdController;
      try {
        final cameras = await availableCameras();
        if (_disposed || gen != _lifecycleGeneration) return;

        if (cameras.isEmpty) {
          if (mounted) {
            setState(() {
              _initializing = false;
              _errorMessage = '未偵測到可用相機';
            });
          }
          return;
        }

        final selectedCamera = cameras.firstWhere(
          (c) => c.lensDirection == CameraLensDirection.back,
          orElse: () => cameras.first,
        );
        _cameraDescription = selectedCamera;

        final imageFormatGroup = Platform.isAndroid
            ? ImageFormatGroup.nv21
            : ImageFormatGroup.bgra8888;

        createdController = CameraController(
          selectedCamera,
          ResolutionPreset.high,
          enableAudio: false,
          imageFormatGroup: imageFormatGroup,
        );

        await createdController.initialize();
        if (_disposed || !mounted || gen != _lifecycleGeneration) {
          await _disposeControllerSafely(createdController);
          return;
        }

        _controller = createdController;
        debugPrint(
          '[Camera] Initialized ${selectedCamera.name} '
          'sensor=${selectedCamera.sensorOrientation} '
          'preview=${createdController.value.previewSize} '
          'format=$imageFormatGroup',
        );

        setState(() {
          _initializing = false;
          _errorMessage = null;
          _isPermissionError = false;
          _torchEnabled = false;
        });

        if (!_isFrozen && gen == _lifecycleGeneration) {
          await _startLiveStreamLocked(createdController, gen);
        }
      } on CameraException catch (e) {
        if (createdController != null) {
          await _disposeControllerSafely(createdController);
        }
        if (_disposed || !mounted || gen != _lifecycleGeneration) return;

        final codeLower = e.code.toLowerCase();
        if (codeLower.contains('ongoing')) {
          // A previous permission prompt is still active; wait briefly and retry.
          debugPrint('[Camera] Permission request already ongoing: ${e.code}');
          setState(() {
            _initializing = false;
            _isPermissionError = true;
            _errorMessage = '正在等候相機權限確認';
          });
          return;
        }

        final isDenied = codeLower.contains('access') ||
            codeLower.contains('permission') ||
            codeLower.contains('denied');
        debugPrint('[Camera] CameraException(${e.code}): ${e.description}');
        setState(() {
          _initializing = false;
          _isPermissionError = isDenied;
          _errorMessage = isDenied
              ? '請允許相機權限以掃描文字'
              : '無法開啟相機（${e.code}）';
        });
      } catch (e) {
        if (createdController != null) {
          await _disposeControllerSafely(createdController);
        }
        if (_disposed || !mounted || gen != _lifecycleGeneration) return;
        debugPrint('[Camera] Unexpected init error: $e');
        setState(() {
          _initializing = false;
          _errorMessage = '無法開啟相機';
        });
      }
    });
  }

  Future<void> _startLiveStreamLocked(
    CameraController controller,
    int gen,
  ) async {
    if (_disposed ||
        gen != _lifecycleGeneration ||
        !controller.value.isInitialized ||
        _isStreaming ||
        _isFrozen) {
      return;
    }

    try {
      _isStreaming = true;
      await controller.startImageStream(
        (image) => _onCameraFrame(image, gen),
      );
    } catch (e) {
      _isStreaming = false;
      debugPrint('[Camera] startImageStream failed: $e');
    }
  }

  Future<void> _stopLiveStream(CameraController? controller) async {
    if (controller == null) {
      _isStreaming = false;
      return;
    }
    _isStreaming = false;
    try {
      if (controller.value.isInitialized &&
          controller.value.isStreamingImages) {
        await controller.stopImageStream();
      }
    } catch (e) {
      debugPrint('[Camera] stopImageStream warning: $e');
    }
  }

  void _onCameraFrame(CameraImage image, int gen) {
    if (_disposed ||
        gen != _lifecycleGeneration ||
        _isFrozen ||
        _isCapturingFreeze ||
        _isProcessingFrame ||
        _cameraDescription == null) {
      return;
    }

    final now = DateTime.now();
    if (now.difference(_lastProcessedAt) < _liveThrottle) return;

    _isProcessingFrame = true;
    _lastProcessedAt = now;

    final orientation =
        _controller?.value.deviceOrientation ?? DeviceOrientation.portraitUp;

    _ocrService
        .recognizeFromCameraImage(
          image: image,
          camera: _cameraDescription!,
          deviceOrientation: orientation,
        )
        .then((result) {
      if (_disposed ||
          !mounted ||
          gen != _lifecycleGeneration ||
          _isFrozen ||
          _isCapturingFreeze ||
          result == null) {
        return;
      }
      setState(() {
        _scanResult = result;
        if (_selectedLineId != null &&
            !result.lines.any((l) => l.id == _selectedLineId)) {
          _selectedLineId = null;
        }
      });
    }).catchError((Object e) {
      debugPrint('[Camera] Live OCR frame error: $e');
    }).whenComplete(() {
      _isProcessingFrame = false;
    });
  }

  /// Captures a high-resolution frame, pauses live scanning, and runs offline
  /// Chinese OCR on the frozen photo.
  Future<void> _freezeAndCapture() async {
    final controller = _controller;
    if (_disposed ||
        controller == null ||
        !controller.value.isInitialized ||
        _isCapturingFreeze) {
      return;
    }

    final gen = ++_lifecycleGeneration;
    setState(() {
      _isCapturingFreeze = true;
    });

    try {
      await _stopLiveStream(controller);
      if (_disposed || !mounted || gen != _lifecycleGeneration) return;

      final shot = await controller.takePicture();
      if (_disposed || !mounted || gen != _lifecycleGeneration) {
        _tryDeletePath(shot.path);
        return;
      }

      final result = await _ocrService.recognizeFromFile(shot.path);
      if (_disposed || !mounted || gen != _lifecycleGeneration) {
        _tryDeletePath(shot.path);
        return;
      }

      _deleteFrozenFile();
      setState(() {
        _frozenImagePath = shot.path;
        _scanResult = result;
        _isFrozen = true;
        _selectedLineId =
            result.lines.isNotEmpty ? result.lines.first.id : null;
        _isCapturingFreeze = false;
      });
    } catch (e) {
      debugPrint('[Camera] Freeze capture failed: $e');
      if (_disposed || !mounted) return;
      setState(() {
        _isCapturingFreeze = false;
      });
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('拍照辨識失敗'),
          duration: Duration(seconds: 2),
        ),
      );
      final current = _controller;
      if (current != null &&
          current.value.isInitialized &&
          !_isFrozen &&
          gen == _lifecycleGeneration) {
        await _startLiveStreamLocked(current, gen);
      }
    }
  }

  Future<void> _resumeLiveScan() async {
    await widget.ttsService.stop();
    _deleteFrozenFile();
    if (_disposed || !mounted) return;

    final gen = ++_lifecycleGeneration;
    setState(() {
      _isFrozen = false;
      _frozenImagePath = null;
      _selectedLineId = null;
      _scanResult = OcrScanResult.empty;
    });

    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      await _initializeCamera();
    } else {
      await _startLiveStreamLocked(controller, gen);
    }
  }

  Future<void> _toggleTorch() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    try {
      final next = !_torchEnabled;
      await controller.setFlashMode(next ? FlashMode.torch : FlashMode.off);
      if (!mounted) return;
      setState(() {
        _torchEnabled = next;
      });
    } catch (_) {
      // Device may lack flash hardware.
    }
  }

  void _deleteFrozenFile() {
    final path = _frozenImagePath;
    _frozenImagePath = null;
    if (path != null) {
      _tryDeletePath(path);
    }
  }

  static void _tryDeletePath(String path) {
    try {
      final file = File(path);
      if (file.existsSync()) {
        file.deleteSync();
      }
    } catch (_) {
      // Ignore temporary cleanup errors.
    }
  }

  OcrAnnotatedLine? get _activeLine {
    if (_scanResult.lines.isEmpty) return null;
    if (_selectedLineId != null) {
      for (final line in _scanResult.lines) {
        if (line.id == _selectedLineId) return line;
      }
    }
    return _scanResult.lines.first;
  }

  void _onLineSelected(OcrAnnotatedLine line) {
    setState(() {
      _selectedLineId = line.id;
    });
    widget.ttsService.speak(line.transliteration.processedText);
  }

  Future<void> _copyActiveOrAll() async {
    final line = _activeLine;
    if (line == null) return;
    await Clipboard.setData(
      ClipboardData(text: line.transliteration.formattedCopyText()),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('已複製'),
        duration: Duration(seconds: 1),
      ),
    );
  }

  void _sendAllToInput() {
    if (_scanResult.lines.isEmpty) return;
    final allText = _scanResult.lines.map((l) => l.text).join('\n');
    widget.onSendToInput(allText);
  }

  /// Computes upright preview dimensions matching [CameraPreview]'s internal
  /// orientation logic so [FittedBox(fit: BoxFit.cover)] never stretches.
  Size _uprightPreviewSize(CameraController controller) {
    final raw = controller.value.previewSize;
    if (raw == null || raw.width <= 0 || raw.height <= 0) {
      return const Size(720, 1280);
    }

    final orientation = controller.value.lockedCaptureOrientation ??
        controller.value.deviceOrientation;
    final isLandscape = orientation == DeviceOrientation.landscapeLeft ||
        orientation == DeviceOrientation.landscapeRight;

    final longSide = raw.width >= raw.height ? raw.width : raw.height;
    final shortSide = raw.width >= raw.height ? raw.height : raw.width;

    return isLandscape ? Size(longSide, shortSide) : Size(shortSide, longSide);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;

    if (_initializing) {
      return const ColoredBox(
        color: Colors.black,
        child: Center(
          child: CircularProgressIndicator(color: Colors.white),
        ),
      );
    }

    if (_errorMessage != null) {
      return ColoredBox(
        color: colorScheme.surface,
        child: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  Icons.no_photography_rounded,
                  size: 44,
                  color: colorScheme.onSurfaceVariant,
                ),
                const SizedBox(height: 12),
                Text(
                  _errorMessage!,
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodyLarge,
                ),
                const SizedBox(height: 16),
                FilledButton.icon(
                  onPressed: _initializeCamera,
                  icon: const Icon(Icons.refresh_rounded, size: 18),
                  label: const Text('重試'),
                ),
              ],
            ),
          ),
        ),
      );
    }

    final controller = _controller;
    final hasLines = _scanResult.lines.isNotEmpty;
    final activeLine = _activeLine;

    return ColoredBox(
      color: Colors.black,
      child: Stack(
        fit: StackFit.expand,
        children: [
          // Full-viewport Camera Preview or Frozen Photo
          if (_isFrozen && _frozenImagePath != null)
            Image.file(
              File(_frozenImagePath!),
              fit: BoxFit.contain,
            )
          else if (controller != null && controller.value.isInitialized)
            Builder(
              builder: (context) {
                final previewSize = _uprightPreviewSize(controller);
                return ClipRect(
                  child: FittedBox(
                    fit: BoxFit.cover,
                    child: SizedBox(
                      width: previewSize.width,
                      height: previewSize.height,
                      child: CameraPreview(controller),
                    ),
                  ),
                );
              },
            ),

          // AR Pronunciation Overlay Layer
          ValueListenableBuilder<String?>(
            valueListenable: widget.ttsService.activeText,
            builder: (context, speakingText, _) {
              return OcrOverlayLayer(
                scanResult: _scanResult,
                fit: _isFrozen ? BoxFit.contain : BoxFit.cover,
                selectedLineId: _selectedLineId,
                speakingText: speakingText,
                bottomReservedHeight: hasLines ? 196.0 : 104.0,
                onLineTap: _onLineSelected,
              );
            },
          ),

          // Minimal bottom overlay: compact result strip (only when text detected)
          // + sleek shutter / flash / voice / copy control bar
          Positioned(
            left: 0,
            right: 0,
            bottom: 0,
            child: SafeArea(
              top: false,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (hasLines && activeLine != null)
                    Container(
                      margin: const EdgeInsets.fromLTRB(12, 0, 12, 10),
                      constraints: const BoxConstraints(maxHeight: 132),
                      decoration: BoxDecoration(
                        color: colorScheme.surface.withValues(alpha: 0.94),
                        borderRadius: BorderRadius.circular(16),
                        boxShadow: const [
                          BoxShadow(
                            color: Color(0x44000000),
                            blurRadius: 12,
                            offset: Offset(0, 4),
                          ),
                        ],
                      ),
                      child: ListView.separated(
                        shrinkWrap: true,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 8,
                        ),
                        itemCount: _scanResult.lines.length,
                        separatorBuilder: (_, _) => Divider(
                          height: 10,
                          color: colorScheme.outlineVariant.withValues(alpha: 0.5),
                        ),
                        itemBuilder: (context, index) {
                          final line = _scanResult.lines[index];
                          final isSelected = activeLine.id == line.id;
                          return InkWell(
                            borderRadius: BorderRadius.circular(8),
                            onTap: () => _onLineSelected(line),
                            child: Padding(
                              padding: const EdgeInsets.symmetric(vertical: 2),
                              child: Row(
                                children: [
                                  Expanded(
                                    child: RubyTextView(
                                      result: line.transliteration,
                                      mode: TransliterationMode.mandarinPinyin,
                                      characterFontSize: 18,
                                      rubyFontSize: 11,
                                      compact: true,
                                      rubyColor: isSelected
                                          ? colorScheme.primary
                                          : colorScheme.onSurfaceVariant,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          );
                        },
                      ),
                    ),

                  // Bottom Control Bar
                  Container(
                    padding: const EdgeInsets.fromLTRB(20, 10, 20, 14),
                    decoration: const BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.topCenter,
                        end: Alignment.bottomCenter,
                        colors: [
                          Color(0x00000000),
                          Color(0xAA000000),
                        ],
                      ),
                    ),
                    child: Row(
                      children: [
                        // Left: Flash / Torch toggle (or Send to Input when frozen)
                        Expanded(
                          child: Align(
                            alignment: Alignment.centerLeft,
                            child: !_isFrozen
                                ? _CircleControlButton(
                                    tooltip: _torchEnabled ? '關閉閃光燈' : '開啟閃光燈',
                                    icon: _torchEnabled
                                        ? Icons.flash_on_rounded
                                        : Icons.flash_off_rounded,
                                    iconColor: _torchEnabled
                                        ? const Color(0xFFFDE68A)
                                        : Colors.white,
                                    onPressed: _toggleTorch,
                                  )
                                : _CircleControlButton(
                                    tooltip: '送至輸入',
                                    icon: Icons.open_in_new_rounded,
                                    onPressed: hasLines ? _sendAllToInput : null,
                                  ),
                          ),
                        ),

                        // Center: Shutter (Freeze) / Resume button
                        GestureDetector(
                          onTap: _isCapturingFreeze
                              ? null
                              : (_isFrozen ? _resumeLiveScan : _freezeAndCapture),
                          child: Semantics(
                            button: true,
                            label: _isFrozen ? '繼續掃描' : '定格拍照',
                            child: Container(
                              width: 64,
                              height: 64,
                              decoration: BoxDecoration(
                                shape: BoxShape.circle,
                                color: _isFrozen
                                    ? colorScheme.primary
                                    : Colors.white,
                                border: Border.all(
                                  color: Colors.white.withValues(alpha: 0.7),
                                  width: 3,
                                ),
                              ),
                              alignment: Alignment.center,
                              child: _isCapturingFreeze
                                  ? const SizedBox(
                                      width: 24,
                                      height: 24,
                                      child: CircularProgressIndicator(
                                        strokeWidth: 2.5,
                                        color: Colors.black87,
                                      ),
                                    )
                                  : Icon(
                                      _isFrozen
                                          ? Icons.play_arrow_rounded
                                          : Icons.camera_alt_rounded,
                                      size: 28,
                                      color: _isFrozen
                                          ? Colors.white
                                          : Colors.black87,
                                    ),
                            ),
                          ),
                        ),

                        // Right: TTS & Copy quick icons
                        Expanded(
                          child: Row(
                            mainAxisAlignment: MainAxisAlignment.end,
                            children: [
                              ValueListenableBuilder<String?>(
                                valueListenable: widget.ttsService.activeText,
                                builder: (context, speakingText, _) {
                                  final isSpeaking = activeLine != null &&
                                      (speakingText == activeLine.text ||
                                          speakingText ==
                                              activeLine.transliteration
                                                  .processedText);
                                  return _CircleControlButton(
                                    tooltip: '播放發音',
                                    icon: isSpeaking
                                        ? Icons.stop_rounded
                                        : Icons.volume_up_rounded,
                                    onPressed: activeLine == null
                                        ? null
                                        : () => _onLineSelected(activeLine),
                                  );
                                },
                              ),
                              const SizedBox(width: 8),
                              _CircleControlButton(
                                tooltip: '複製',
                                icon: Icons.copy_rounded,
                                onPressed: hasLines ? _copyActiveOrAll : null,
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CircleControlButton extends StatelessWidget {
  const _CircleControlButton({
    required this.tooltip,
    required this.icon,
    required this.onPressed,
    this.iconColor = Colors.white,
  });

  final String tooltip;
  final IconData icon;
  final VoidCallback? onPressed;
  final Color iconColor;

  @override
  Widget build(BuildContext context) {
    final enabled = onPressed != null;
    return Material(
      color: Colors.black.withValues(alpha: enabled ? 0.52 : 0.25),
      shape: const CircleBorder(),
      child: IconButton(
        tooltip: tooltip,
        onPressed: onPressed,
        icon: Icon(
          icon,
          size: 20,
          color: enabled ? iconColor : Colors.white.withValues(alpha: 0.35),
        ),
      ),
    );
  }
}
