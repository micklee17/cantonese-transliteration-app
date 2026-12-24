import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'core/engine/transliteration_pipeline.dart';
import 'services/engine_loader.dart';
import 'services/tts_service.dart';
import 'ui/home_shell.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const CantoneseTransliterationApp());
}

class CantoneseTransliterationApp extends StatefulWidget {
  const CantoneseTransliterationApp({
    super.key,
    this.pipelineOverride,
    this.ttsOverride,
  });

  /// Optional test injections for widget testing without platform channels.
  final CantoneseTransliterationPipeline? pipelineOverride;
  final CantoneseTtsService? ttsOverride;

  @override
  State<CantoneseTransliterationApp> createState() =>
      _CantoneseTransliterationAppState();
}

class _CantoneseTransliterationAppState
    extends State<CantoneseTransliterationApp> {
  late final CantoneseTtsService _ttsService;
  late final Future<CantoneseTransliterationPipeline> _pipelineFuture;
  CantoneseTransliterationPipeline? _loadedPipeline;

  @override
  void initState() {
    super.initState();
    _ttsService = widget.ttsOverride ?? SystemCantoneseTtsService();
    _ttsService.initialize();
    _pipelineFuture = widget.pipelineOverride != null
        ? Future<CantoneseTransliterationPipeline>.value(
            widget.pipelineOverride,
          )
        : CantoneseEngineLoader.loadFromAssets().then((pipeline) {
            _loadedPipeline = pipeline;
            return pipeline;
          });
  }

  @override
  void dispose() {
    if (widget.pipelineOverride == null) {
      unawaited(_loadedPipeline?.dispose());
    }
    if (widget.ttsOverride == null) {
      _ttsService.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFF0D6E6E),
      brightness: Brightness.light,
    );

    return MaterialApp(
      title: '粵語音譯',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: colorScheme,
        segmentedButtonTheme: SegmentedButtonThemeData(
          style: ButtonStyle(
            shape: WidgetStatePropertyAll(
              RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
            ),
            textStyle: const WidgetStatePropertyAll(
              TextStyle(fontWeight: FontWeight.w700, fontSize: 14),
            ),
          ),
        ),
      ),
      home: FutureBuilder<CantoneseTransliterationPipeline>(
        future: _pipelineFuture,
        builder: (context, snapshot) {
          if (snapshot.hasError) {
            return Scaffold(
              body: Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Text(
                    '本地粵語詞庫載入失敗：${snapshot.error}',
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            );
          }

          final pipeline = snapshot.data;
          if (pipeline == null) {
            return Scaffold(
              backgroundColor: const Color(0xFFF4F6F8),
              body: Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 56,
                      height: 56,
                      decoration: BoxDecoration(
                        color: colorScheme.primary,
                        borderRadius: BorderRadius.circular(16),
                      ),
                      alignment: Alignment.center,
                      child: const Text(
                        '粵',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 28,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                    const SizedBox(height: 16),
                    const CircularProgressIndicator(),
                    const SizedBox(height: 12),
                    const Text('正在載入本地粵語音譯詞庫...'),
                  ],
                ),
              ),
            );
          }

          return HomeShell(
            pipeline: pipeline,
            ttsService: _ttsService,
          );
        },
      ),
    );
  }
}
