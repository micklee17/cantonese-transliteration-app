import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import '../core/engine/local_cantonese_model_runner.dart';
import '../core/engine/onnx_t5gemma2_model_runner.dart';
import '../core/engine/v2_2_deterministic_rules.dart';

/// Resolves and manages V2.2 offline ONNX model files stored in:
/// - `<ApplicationSupportDirectory>/models/v2_2/` (Android & iOS)
/// - `<ApplicationDocumentsDirectory>/models/v2_2/` (iOS Finder / Files sharing)
/// - `<ExternalStorageDirectory>/models/v2_2/` (Android only, guarded by
///   [Platform.isAndroid])
/// - Optional bundled dev assets (`assets/models/v2_2/`)
///
/// Falls back gracefully to [NoOpModelRunner] when model weights are absent.
class LocalModelManager {
  LocalModelManager({
    Future<Directory> Function()? supportDirProvider,
    Future<Directory> Function()? documentsDirProvider,
    Future<Directory?> Function()? externalDirProvider,
    Future<Set<String>> Function()? bundledAssetKeysProvider,
    Future<ByteData> Function(String key)? assetLoader,
    bool? isAndroidOverride,
    bool? isIosOverride,
  })  : _supportDirProvider =
            supportDirProvider ?? getApplicationSupportDirectory,
        _documentsDirProvider =
            documentsDirProvider ?? getApplicationDocumentsDirectory,
        _externalDirProvider =
            externalDirProvider ?? getExternalStorageDirectory,
        _bundledAssetKeysProvider =
            bundledAssetKeysProvider ?? _defaultAssetKeysProvider,
        _assetLoader = assetLoader ?? rootBundle.load,
        _isAndroid = isAndroidOverride ?? Platform.isAndroid,
        _isIos = isIosOverride ?? Platform.isIOS;

  static const String modelSubdir = 'models/v2_2';
  static const String encoderFileName = 'encoder_model_quantized.onnx';
  static const String decoderFileName = 'decoder_model_quantized.onnx';
  static const String tokenizerFileName = 'tokenizer.json';
  static const String bundledAssetPrefix = 'assets/models/v2_2';

  static const List<String> requiredFileNames = <String>[
    encoderFileName,
    decoderFileName,
    tokenizerFileName,
  ];

  final Future<Directory> Function() _supportDirProvider;
  final Future<Directory> Function() _documentsDirProvider;
  final Future<Directory?> Function() _externalDirProvider;
  final Future<Set<String>> Function() _bundledAssetKeysProvider;
  final Future<ByteData> Function(String key) _assetLoader;
  final bool _isAndroid;
  final bool _isIos;

  static Future<Set<String>> _defaultAssetKeysProvider() async {
    try {
      final manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
      return manifest.listAssets().toSet();
    } catch (_) {
      return const <String>{};
    }
  }

  /// Checks device storage (and optional dev asset bundle) for all required
  /// V2.2 model files. Returns `null` when any required file is missing.
  Future<LocalModelFiles?> resolveModelFiles() async {
    Directory? supportDir;
    try {
      supportDir = await _supportDirProvider();
    } catch (_) {
      supportDir = null;
    }

    if (supportDir != null) {
      final supportModelsDir = _joinDir(supportDir, modelSubdir);
      final foundInSupport = _checkDirectory(
        supportModelsDir,
        sourceLabel: 'app_support',
      );
      if (foundInSupport != null) {
        return foundInSupport;
      }
    }

    if (_isIos) {
      Directory? documentsDir;
      try {
        documentsDir = await _documentsDirProvider();
      } catch (_) {
        documentsDir = null;
      }
      if (documentsDir != null) {
        final documentsModelsDir = _joinDir(documentsDir, modelSubdir);
        final foundInDocuments = _checkDirectory(
          documentsModelsDir,
          sourceLabel: 'ios_documents',
        );
        if (foundInDocuments != null) {
          return foundInDocuments;
        }
      }
    }

    if (_isAndroid) {
      Directory? externalDir;
      try {
        externalDir = await _externalDirProvider();
      } catch (_) {
        externalDir = null;
      }
      if (externalDir != null) {
        final externalModelsDir = _joinDir(externalDir, modelSubdir);
        final foundInExternal = _checkDirectory(
          externalModelsDir,
          sourceLabel: 'android_external',
        );
        if (foundInExternal != null) {
          return foundInExternal;
        }
      }
    }

    if (supportDir != null) {
      final copiedFromAssets = await _tryCopyFromBundledAssets(
        _joinDir(supportDir, modelSubdir),
      );
      if (copiedFromAssets != null) {
        return copiedFromAssets;
      }
    }

    return null;
  }

  /// Creates the L2 model runner if model files exist on device, or falls back
  /// cleanly to [NoOpModelRunner] without throwing.
  Future<LocalCantoneseModelRunner> createModelRunner({
    V22DeterministicRules? rules,
    int intraOpNumThreads = 4,
  }) async {
    try {
      final files = await resolveModelFiles();
      if (files == null) {
        debugPrint(
          '[L2-ONNX] Local V2.2 model files not found; '
          'using fast L0/L1 cache mode (NoOpModelRunner).',
        );
        return const NoOpModelRunner();
      }

      debugPrint(
        '[L2-ONNX] Detected V2.2 model files in ${files.sourceLabel}: '
        '${files.encoderPath}',
      );
      return OnnxT5Gemma2ModelRunner(
        modelFiles: files,
        intraOpNumThreads: intraOpNumThreads,
        rules: rules,
      );
    } catch (e) {
      debugPrint(
        '[L2-ONNX] Model manager degraded safely to NoOpModelRunner: $e',
      );
      return const NoOpModelRunner();
    }
  }

  static Directory _joinDir(Directory base, String relative) {
    final sep = Platform.pathSeparator;
    final cleanRel = relative.replaceAll('/', sep);
    return Directory('${base.path}$sep$cleanRel');
  }

  static LocalModelFiles? _checkDirectory(
    Directory dir, {
    required String sourceLabel,
  }) {
    if (!dir.existsSync()) return null;
    final sep = Platform.pathSeparator;
    final encoderFile = File('${dir.path}$sep$encoderFileName');
    final decoderFile = File('${dir.path}$sep$decoderFileName');
    final tokenizerFile = File('${dir.path}$sep$tokenizerFileName');

    if (!_isNonEmptyFile(encoderFile) ||
        !_isNonEmptyFile(decoderFile) ||
        !_isNonEmptyFile(tokenizerFile)) {
      return null;
    }

    return LocalModelFiles(
      encoderPath: encoderFile.path,
      decoderPath: decoderFile.path,
      tokenizerPath: tokenizerFile.path,
      sourceLabel: sourceLabel,
    );
  }

  static bool _isNonEmptyFile(File file) {
    try {
      return file.existsSync() && file.lengthSync() > 0;
    } catch (_) {
      return false;
    }
  }

  Future<LocalModelFiles?> _tryCopyFromBundledAssets(Directory targetDir) async {
    try {
      final assetKeys = await _bundledAssetKeysProvider();
      for (final fileName in requiredFileNames) {
        if (!assetKeys.contains('$bundledAssetPrefix/$fileName')) {
          return null;
        }
      }

      if (!targetDir.existsSync()) {
        targetDir.createSync(recursive: true);
      }

      final sep = Platform.pathSeparator;
      for (final fileName in requiredFileNames) {
        final assetKey = '$bundledAssetPrefix/$fileName';
        final targetFile = File('${targetDir.path}$sep$fileName');
        if (_isNonEmptyFile(targetFile)) continue;

        final bytes = await _assetLoader(assetKey);
        final tmpFile = File('${targetFile.path}.tmp');
        await tmpFile.writeAsBytes(
          bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes),
          flush: true,
        );
        if (targetFile.existsSync()) {
          await targetFile.delete();
        }
        await tmpFile.rename(targetFile.path);
      }

      return _checkDirectory(targetDir, sourceLabel: 'bundled_assets');
    } catch (e) {
      debugPrint('[L2-ONNX] Bundled asset check/copy skipped: $e');
      return null;
    }
  }
}
