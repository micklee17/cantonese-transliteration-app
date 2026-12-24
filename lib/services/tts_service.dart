import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_tts/flutter_tts.dart';

/// Abstraction for Cantonese text-to-speech playback.
abstract class CantoneseTtsService {
  ValueListenable<String?> get activeText;
  ValueListenable<double> get speechRate;
  bool get isCantoneseVoiceAvailable;

  Future<void> initialize();
  Future<void> speak(String text);
  Future<void> stop();
  Future<void> setSpeechRate(double rate);
  Future<void> dispose();
}

/// System TTS implementation backed by `flutter_tts`, preferring `zh-HK`
/// Cantonese voices on Android and iOS.
class SystemCantoneseTtsService implements CantoneseTtsService {
  SystemCantoneseTtsService({FlutterTts? tts}) : _tts = tts ?? FlutterTts();

  final FlutterTts _tts;
  final ValueNotifier<String?> _activeText = ValueNotifier<String?>(null);
  final ValueNotifier<double> _speechRate = ValueNotifier<double>(0.45);

  bool _initialized = false;
  bool _hasCantoneseVoice = true;

  @override
  ValueListenable<String?> get activeText => _activeText;

  @override
  ValueListenable<double> get speechRate => _speechRate;

  @override
  bool get isCantoneseVoiceAvailable => _hasCantoneseVoice;

  @override
  Future<void> initialize() async {
    if (_initialized) return;
    _initialized = true;

    try {
      if (!kIsWeb && Platform.isIOS) {
        // Configure AVAudioSession so Cantonese TTS plays audibly even when
        // the iOS hardware mute switch is on or other apps hold audio focus.
        await _tts.setSharedInstance(true);
        await _tts.setIosAudioCategory(
          IosTextToSpeechAudioCategory.playback,
          <IosTextToSpeechAudioCategoryOptions>[
            IosTextToSpeechAudioCategoryOptions.allowBluetooth,
            IosTextToSpeechAudioCategoryOptions.allowBluetoothA2DP,
            IosTextToSpeechAudioCategoryOptions.mixWithOthers,
            IosTextToSpeechAudioCategoryOptions.duckOthers,
          ],
          IosTextToSpeechAudioMode.spokenAudio,
        );
      }

      await _tts.awaitSpeakCompletion(false);
      await _tts.setVolume(1.0);
      await _tts.setPitch(1.0);
      await _tts.setSpeechRate(_speechRate.value);

      final selectedLocale = await _selectBestCantoneseLocale();
      if (selectedLocale != null) {
        await _tts.setLanguage(selectedLocale);
        _hasCantoneseVoice = true;
      } else {
        // Fallback to zh-HK even if engine did not report availability cleanly.
        await _tts.setLanguage('zh-HK');
        _hasCantoneseVoice = false;
      }

      _tts.setCompletionHandler(() {
        _activeText.value = null;
      });
      _tts.setCancelHandler(() {
        _activeText.value = null;
      });
      _tts.setErrorHandler((_) {
        _activeText.value = null;
      });
    } catch (_) {
      _hasCantoneseVoice = false;
    }
  }

  Future<String?> _selectBestCantoneseLocale() async {
    const preferredLocales = <String>[
      'zh-HK',
      'yue-HK',
      'yue-Hant-HK',
      'zh_HK',
      'yue',
    ];

    try {
      for (final locale in preferredLocales) {
        final available = await _tts.isLanguageAvailable(locale);
        if (available == true || available == 1) {
          return locale;
        }
      }

      final dynamic languages = await _tts.getLanguages;
      if (languages is List) {
        for (final entry in languages) {
          final normalized = entry.toString().toLowerCase();
          if (normalized.contains('hk') || normalized.contains('yue')) {
            return entry.toString();
          }
        }
      }
    } catch (_) {
      // Ignore platform query errors on unsupported test environments.
    }
    return null;
  }

  @override
  Future<void> speak(String text) async {
    final cleaned = text.trim();
    if (cleaned.isEmpty) return;

    if (!_initialized) {
      await initialize();
    }

    if (_activeText.value == cleaned) {
      await stop();
      return;
    }

    try {
      await _tts.stop();
      _activeText.value = cleaned;
      await _tts.speak(cleaned);
    } catch (_) {
      _activeText.value = null;
    }
  }

  @override
  Future<void> stop() async {
    _activeText.value = null;
    try {
      await _tts.stop();
    } catch (_) {
      // Ignore stop errors when engine is idle.
    }
  }

  @override
  Future<void> setSpeechRate(double rate) async {
    final clamped = rate.clamp(0.25, 0.85);
    _speechRate.value = clamped;
    try {
      await _tts.setSpeechRate(clamped);
    } catch (_) {
      // Ignore on unsupported platforms.
    }
  }

  @override
  Future<void> dispose() async {
    await stop();
    _activeText.dispose();
    _speechRate.dispose();
  }
}
