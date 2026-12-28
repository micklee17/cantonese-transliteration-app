import 'package:material_ui/material_ui.dart';

import '../../core/models/transliteration_mode.dart';
import '../../core/models/transliteration_result.dart';
import '../../core/models/transliteration_token.dart';

/// Renders Chinese text with per-character aligned Cantonese pronunciation
/// displayed directly above each character (Ruby annotation layout).
///
/// Tapping any Chinese character or phrase triggers [onPhraseTap] so users can
/// hear Cantonese TTS for that phrase.
class RubyTextView extends StatelessWidget {
  const RubyTextView({
    super.key,
    required this.result,
    this.mode = TransliterationMode.mandarinPinyin,
    this.onPhraseTap,
    this.highlightedText,
    this.characterFontSize = 26,
    this.rubyFontSize = 12,
    this.characterColor,
    this.rubyColor,
    this.compact = false,
  });

  final TransliterationResult result;
  final TransliterationMode mode;
  final ValueChanged<String>? onPhraseTap;
  final String? highlightedText;
  final double characterFontSize;
  final double rubyFontSize;
  final Color? characterColor;
  final Color? rubyColor;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;
    final charColor = characterColor ?? colorScheme.onSurface;
    final annotationColor = rubyColor ?? colorScheme.primary;

    final paragraphs = _splitIntoLines(result.tokens);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        for (var lineIdx = 0; lineIdx < paragraphs.length; lineIdx++) ...[
          if (lineIdx > 0) SizedBox(height: compact ? 6 : 12),
          Wrap(
            spacing: compact ? 3 : 6,
            runSpacing: compact ? 4 : 10,
            crossAxisAlignment: WrapCrossAlignment.end,
            children: _buildLineWidgets(
              context: context,
              tokens: paragraphs[lineIdx],
              charColor: charColor,
              annotationColor: annotationColor,
            ),
          ),
        ],
      ],
    );
  }

  List<List<TransliterationToken>> _splitIntoLines(
    List<TransliterationToken> tokens,
  ) {
    final lines = <List<TransliterationToken>>[<TransliterationToken>[]];
    for (final token in tokens) {
      if (token.character == '\n') {
        lines.add(<TransliterationToken>[]);
      } else {
        lines.last.add(token);
      }
    }
    return lines;
  }

  List<Widget> _buildLineWidgets({
    required BuildContext context,
    required List<TransliterationToken> tokens,
    required Color charColor,
    required Color annotationColor,
  }) {
    // Group contiguous tokens sharing the same phraseGroupId so tapping a
    // multi-character word (e.g. 乾炒牛河) speaks the full matched phrase.
    final groups = <List<TransliterationToken>>[];
    for (final token in tokens) {
      if (groups.isNotEmpty &&
          token.isCjk &&
          groups.last.first.isCjk &&
          token.phraseGroupId == groups.last.first.phraseGroupId) {
        groups.last.add(token);
      } else {
        groups.add(<TransliterationToken>[token]);
      }
    }

    final colorScheme = Theme.of(context).colorScheme;
    final widgets = <Widget>[];

    for (final group in groups) {
      if (!group.first.isCjk) {
        final text = group.map((t) => t.character).join();
        if (text.trim().isEmpty) {
          widgets.add(SizedBox(width: compact ? 6 : 10));
          continue;
        }
        widgets.add(
          Padding(
            padding: EdgeInsets.only(bottom: compact ? 1 : 2),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  ' ',
                  style: TextStyle(fontSize: rubyFontSize, height: 1.15),
                ),
                Text(
                  text,
                  style: TextStyle(
                    fontSize: characterFontSize * 0.9,
                    color: charColor.withValues(alpha: 0.78),
                    height: 1.2,
                  ),
                ),
              ],
            ),
          ),
        );
        continue;
      }

      final phraseText = group.map((t) => t.character).join();
      final isHighlighted =
          highlightedText != null && highlightedText == phraseText;

      final phraseWidget = AnimatedContainer(
        duration: const Duration(milliseconds: 160),
        padding: EdgeInsets.symmetric(
          horizontal: compact ? 2 : 3,
          vertical: compact ? 1 : 2,
        ),
        decoration: BoxDecoration(
          color: isHighlighted
              ? colorScheme.primaryContainer.withValues(alpha: 0.85)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(8),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            for (var i = 0; i < group.length; i++) ...[
              if (i > 0) SizedBox(width: compact ? 3 : 5),
              _RubyCharCell(
                token: group[i],
                mode: mode,
                characterFontSize: characterFontSize,
                rubyFontSize: rubyFontSize,
                charColor: charColor,
                annotationColor: annotationColor,
                compact: compact,
              ),
            ],
          ],
        ),
      );

      if (onPhraseTap != null) {
        widgets.add(
          Material(
            color: Colors.transparent,
            child: InkWell(
              borderRadius: BorderRadius.circular(8),
              onTap: () => onPhraseTap!(phraseText),
              child: phraseWidget,
            ),
          ),
        );
      } else {
        widgets.add(phraseWidget);
      }
    }

    return widgets;
  }
}

class _RubyCharCell extends StatelessWidget {
  const _RubyCharCell({
    required this.token,
    required this.mode,
    required this.characterFontSize,
    required this.rubyFontSize,
    required this.charColor,
    required this.annotationColor,
    required this.compact,
  });

  final TransliterationToken token;
  final TransliterationMode mode;
  final double characterFontSize;
  final double rubyFontSize;
  final Color charColor;
  final Color annotationColor;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final annotation = token.annotationFor(mode) ?? '';
    return ConstrainedBox(
      constraints: BoxConstraints(minWidth: compact ? 22 : 30),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            annotation,
            textAlign: TextAlign.center,
            style: TextStyle(
              fontSize: rubyFontSize,
              fontWeight: FontWeight.w700,
              letterSpacing: 0.1,
              color: annotationColor,
              height: 1.15,
            ),
          ),
          SizedBox(height: compact ? 1 : 2),
          Text(
            token.character,
            textAlign: TextAlign.center,
            style: TextStyle(
              fontSize: characterFontSize,
              fontWeight: FontWeight.w500,
              color: charColor,
              height: 1.15,
            ),
          ),
        ],
      ),
    );
  }
}
