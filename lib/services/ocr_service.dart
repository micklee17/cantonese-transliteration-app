import 'dart:io';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

import '../core/engine/transliteration_pipeline.dart';
import '../core/models/transliteration_result.dart';

/// A single recognized text line containing Chinese characters, paired with
/// its bounding box in image pixel coordinates and Cantonese transliteration.
class OcrAnnotatedLine {
  const OcrAnnotatedLine({
    required this.id,
    required this.text,
    required this.boundingBox,
    required this.transliteration,
  });

  final String id;
  final String text;
  final Rect boundingBox;
  final TransliterationResult transliteration;
}

/// Complete OCR scan output for one camera frame or captured photo.
class OcrScanResult {
  const OcrScanResult({
    required this.lines,
    required this.imageSize,
  });

  final List<OcrAnnotatedLine> lines;

  /// Oriented (upright) pixel dimensions of the source image matching [lines]'s
  /// bounding boxes.
  final Size imageSize;

  static const OcrScanResult empty = OcrScanResult(
    lines: <OcrAnnotatedLine>[],
    imageSize: Size.zero,
  );
}

/// Decoupled OCR interface so Android (ML Kit Chinese) and iOS
/// implementations can be swapped cleanly.
abstract class CantoneseOcrService {
  Future<OcrScanResult> recognizeFromFile(String filePath);

  Future<OcrScanResult?> recognizeFromCameraImage({
    required CameraImage image,
    required CameraDescription camera,
    required DeviceOrientation deviceOrientation,
  });

  Future<void> dispose();
}

/// Offline Chinese OCR service powered by Google ML Kit Text Recognition.
class MlKitChineseOcrService implements CantoneseOcrService {
  MlKitChineseOcrService({
    required this.pipeline,
  }) : _textRecognizer = TextRecognizer(script: TextRecognitionScript.chinese);

  final CantoneseTransliterationPipeline pipeline;
  final TextRecognizer _textRecognizer;
  bool _disposed = false;
  bool _loggedFirstLiveFrame = false;
  DateTime _lastErrorLogAt = DateTime.fromMillisecondsSinceEpoch(0);

  static final RegExp _cjkRegex = RegExp(r'[\u3400-\u4DBF\u4E00-\u9FFF]');

  static const Map<DeviceOrientation, int> _orientations =
      <DeviceOrientation, int>{
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  @override
  Future<OcrScanResult> recognizeFromFile(String filePath) async {
    if (_disposed) return OcrScanResult.empty;

    final file = File(filePath);
    final bytes = await file.readAsBytes();
    final codec = await ui.instantiateImageCodec(bytes);
    final frame = await codec.getNextFrame();
    final imageSize = Size(
      frame.image.width.toDouble(),
      frame.image.height.toDouble(),
    );
    frame.image.dispose();
    codec.dispose();

    if (_disposed) return OcrScanResult.empty;

    final inputImage = InputImage.fromFilePath(filePath);
    final recognized = await _textRecognizer.processImage(inputImage);
    final result = _buildScanResult(recognized, imageSize);
    debugPrint(
      '[OCR] File recognition complete: '
      '${result.lines.length} CJK lines '
      '(${recognized.blocks.length} raw blocks, '
      '${imageSize.width.toInt()}x${imageSize.height.toInt()})',
    );
    return result;
  }

  @override
  Future<OcrScanResult?> recognizeFromCameraImage({
    required CameraImage image,
    required CameraDescription camera,
    required DeviceOrientation deviceOrientation,
  }) async {
    if (_disposed) return null;

    final rotation = _resolveRotation(camera, deviceOrientation);
    if (rotation == null) return null;

    final inputImage = _buildInputImageFromCamera(
      image: image,
      rotation: rotation,
    );
    if (inputImage == null) return null;

    try {
      final recognized = await _textRecognizer.processImage(inputImage);
      if (_disposed) return null;

      // On Android, ML Kit rotates the raw sensor buffer by `rotation` and
      // returns bounding boxes in upright coordinates. Swap width/height when
      // rotated 90° or 270°.
      // On iOS, camera_avfoundation streams already-upright BGRA8888 buffers
      // matching display orientation, so image width/height are already upright.
      final shouldSwapAxes = Platform.isAndroid &&
          (rotation == InputImageRotation.rotation90deg ||
              rotation == InputImageRotation.rotation270deg);
      final uprightSize = shouldSwapAxes
          ? Size(image.height.toDouble(), image.width.toDouble())
          : Size(image.width.toDouble(), image.height.toDouble());

      final result = _buildScanResult(recognized, uprightSize);
      if (!_loggedFirstLiveFrame) {
        _loggedFirstLiveFrame = true;
        debugPrint(
          '[OCR] Live stream active: '
          '${image.width}x${image.height} -> upright '
          '${uprightSize.width.toInt()}x${uprightSize.height.toInt()}, '
          'rawBlocks=${recognized.blocks.length}, '
          'cjkLines=${result.lines.length}',
        );
      }
      return result;
    } catch (e) {
      _logThrottledError('Frame OCR failed: $e');
      return null;
    }
  }

  InputImage? _buildInputImageFromCamera({
    required CameraImage image,
    required InputImageRotation rotation,
  }) {
    if (image.planes.isEmpty || image.width <= 0 || image.height <= 0) {
      return null;
    }

    final rawFormat = image.format.raw;
    final parsedFormat =
        rawFormat is int ? InputImageFormatValue.fromRawValue(rawFormat) : null;

    if (Platform.isAndroid) {
      // Primary path: single-plane NV21 (requested via ImageFormatGroup.nv21).
      if (parsedFormat == InputImageFormat.nv21 && image.planes.length == 1) {
        final plane = image.planes.first;
        return InputImage.fromBytes(
          bytes: plane.bytes,
          metadata: InputImageMetadata(
            size: Size(image.width.toDouble(), image.height.toDouble()),
            rotation: rotation,
            format: InputImageFormat.nv21,
            bytesPerRow: plane.bytesPerRow,
          ),
        );
      }

      // Fallback path: if a device/driver still emits 3-plane YUV_420_888,
      // pack Y + interleaved VU into a contiguous NV21 buffer so ML Kit never
      // silently drops frames.
      if (parsedFormat == InputImageFormat.yuv_420_888 &&
          image.planes.length >= 3) {
        final nv21Bytes = _convertYuv420ToNv21(image);
        return InputImage.fromBytes(
          bytes: nv21Bytes,
          metadata: InputImageMetadata(
            size: Size(image.width.toDouble(), image.height.toDouble()),
            rotation: rotation,
            format: InputImageFormat.nv21,
            bytesPerRow: image.width,
          ),
        );
      }

      _logThrottledError(
        'Unsupported Android camera format raw=$rawFormat '
        'planes=${image.planes.length}',
      );
      return null;
    }

    if (Platform.isIOS) {
      if (parsedFormat == InputImageFormat.bgra8888 &&
          image.planes.length == 1) {
        final plane = image.planes.first;
        return InputImage.fromBytes(
          bytes: plane.bytes,
          metadata: InputImageMetadata(
            size: Size(image.width.toDouble(), image.height.toDouble()),
            rotation: rotation,
            format: InputImageFormat.bgra8888,
            bytesPerRow: plane.bytesPerRow,
          ),
        );
      }

      _logThrottledError(
        'Unsupported iOS camera format raw=$rawFormat '
        'planes=${image.planes.length}',
      );
      return null;
    }

    return null;
  }

  /// Packs a 3-plane Android YUV_420_888 [CameraImage] into NV21 (Y + VU).
  static Uint8List _convertYuv420ToNv21(CameraImage image) {
    final width = image.width;
    final height = image.height;
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];

    final out = Uint8List(width * height * 3 ~/ 2);
    var offset = 0;

    // Copy Y plane stripping row padding.
    final yBytes = yPlane.bytes;
    final yRowStride = yPlane.bytesPerRow;
    if (yRowStride == width) {
      final yCount = width * height;
      out.setRange(0, yCount, yBytes);
      offset = yCount;
    } else {
      for (var row = 0; row < height; row++) {
        final rowStart = row * yRowStride;
        out.setRange(offset, offset + width, yBytes, rowStart);
        offset += width;
      }
    }

    // Interleave V and U chroma planes into NV21 VU pairs.
    final uBytes = uPlane.bytes;
    final vBytes = vPlane.bytes;
    final uRowStride = uPlane.bytesPerRow;
    final vRowStride = vPlane.bytesPerRow;
    final uPixelStride = uPlane.bytesPerPixel ?? 1;
    final vPixelStride = vPlane.bytesPerPixel ?? 1;
    final halfHeight = height ~/ 2;
    final halfWidth = width ~/ 2;

    for (var row = 0; row < halfHeight; row++) {
      final uRowStart = row * uRowStride;
      final vRowStart = row * vRowStride;
      for (var col = 0; col < halfWidth; col++) {
        final vIdx = vRowStart + col * vPixelStride;
        final uIdx = uRowStart + col * uPixelStride;
        out[offset++] = vIdx < vBytes.length ? vBytes[vIdx] : 128;
        out[offset++] = uIdx < uBytes.length ? uBytes[uIdx] : 128;
      }
    }

    return out;
  }

  InputImageRotation? _resolveRotation(
    CameraDescription camera,
    DeviceOrientation deviceOrientation,
  ) {
    if (Platform.isIOS) {
      // camera_avfoundation delivers already-oriented BGRA8888 frames.
      return InputImageRotation.rotation0deg;
    }

    final sensorOrientation = camera.sensorOrientation;
    var rotationCompensation = _orientations[deviceOrientation];
    if (rotationCompensation == null) return null;

    if (camera.lensDirection == CameraLensDirection.front) {
      rotationCompensation = (sensorOrientation + rotationCompensation) % 360;
    } else {
      rotationCompensation =
          (sensorOrientation - rotationCompensation + 360) % 360;
    }
    return InputImageRotationValue.fromRawValue(rotationCompensation);
  }

  OcrScanResult _buildScanResult(RecognizedText recognized, Size imageSize) {
    final annotatedLines = <OcrAnnotatedLine>[];
    var idx = 0;

    for (final block in recognized.blocks) {
      for (final line in block.lines) {
        final rawText = line.text.trim();
        if (rawText.isEmpty || !_cjkRegex.hasMatch(rawText)) {
          continue;
        }
        // Camera menu scanning strictly uses the synchronous L0/L1 path so
        // whitelisted dishes and entities are never rewritten by async L2.
        final transliteration = pipeline.transliterateSync(rawText);
        if (transliteration.formattedPronunciation().isEmpty) {
          continue;
        }
        annotatedLines.add(
          OcrAnnotatedLine(
            id: 'line_${idx++}',
            text: rawText,
            boundingBox: line.boundingBox,
            transliteration: transliteration,
          ),
        );
      }
    }

    return OcrScanResult(
      lines: annotatedLines,
      imageSize: imageSize,
    );
  }

  void _logThrottledError(String message) {
    final now = DateTime.now();
    if (now.difference(_lastErrorLogAt) >= const Duration(seconds: 3)) {
      _lastErrorLogAt = now;
      debugPrint('[OCR] $message');
    }
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    await _textRecognizer.close();
  }
}
