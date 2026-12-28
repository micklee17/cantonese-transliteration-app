import 'package:material_ui/material_ui.dart';

import '../../core/engine/transliteration_pipeline.dart';
import '../../services/tts_service.dart';
import 'screens/camera_scan_screen.dart';
import 'screens/text_input_screen.dart';

enum AppWorkMode { input, scan }

/// Minimal top-level shell with a clean 「輸入 / 掃描」 mode switcher.
class HomeShell extends StatefulWidget {
  const HomeShell({
    super.key,
    required this.pipeline,
    required this.ttsService,
  });

  final CantoneseTransliterationPipeline pipeline;
  final CantoneseTtsService ttsService;

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  AppWorkMode _mode = AppWorkMode.input;
  late final TextEditingController _inputController;

  @override
  void initState() {
    super.initState();
    _inputController = TextEditingController();
  }

  @override
  void dispose() {
    _inputController.dispose();
    super.dispose();
  }

  void _switchMode(AppWorkMode nextMode) {
    if (_mode == nextMode) return;
    widget.ttsService.stop();
    setState(() {
      _mode = nextMode;
    });
  }

  void _handleSendFromOcr(String text) {
    _inputController.text = text;
    _inputController.selection = TextSelection.collapsed(offset: text.length);
    _switchMode(AppWorkMode.input);
  }

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;

    return Scaffold(
      backgroundColor: const Color(0xFFF5F7F9),
      appBar: AppBar(
        backgroundColor: colorScheme.surface,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        toolbarHeight: 60,
        titleSpacing: 16,
        title: SizedBox(
          width: double.infinity,
          child: SegmentedButton<AppWorkMode>(
            showSelectedIcon: false,
            segments: const <ButtonSegment<AppWorkMode>>[
              ButtonSegment<AppWorkMode>(
                value: AppWorkMode.input,
                icon: Icon(Icons.keyboard_alt_outlined, size: 18),
                label: Text('輸入'),
              ),
              ButtonSegment<AppWorkMode>(
                value: AppWorkMode.scan,
                icon: Icon(Icons.camera_alt_outlined, size: 18),
                label: Text('掃描'),
              ),
            ],
            selected: <AppWorkMode>{_mode},
            onSelectionChanged: (selection) {
              if (selection.isNotEmpty) {
                _switchMode(selection.first);
              }
            },
          ),
        ),
      ),
      // Mount CameraScanScreen only while active so hardware is released
      // immediately upon switching back to TextInputScreen.
      body: _mode == AppWorkMode.input
          ? TextInputScreen(
              pipeline: widget.pipeline,
              ttsService: widget.ttsService,
              controller: _inputController,
            )
          : CameraScanScreen(
              pipeline: widget.pipeline,
              ttsService: widget.ttsService,
              onSendToInput: _handleSendFromOcr,
            ),
    );
  }
}
