import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../../core/models/transliteration_mode.dart';
import '../../services/ocr_service.dart';

/// Maps ML Kit image-space bounding boxes into viewport coordinates and renders
/// tappable Cantonese transliteration pills directly above detected Chinese text.
class OcrOverlayLayer extends StatelessWidget {
  const OcrOverlayLayer({
    super.key,
    required this.scanResult,
    required this.fit,
    required this.onLineTap,
    this.selectedLineId,
    this.speakingText,
    this.mode = TransliterationMode.mandarinPinyin,
    this.bottomReservedHeight = 96.0,
  });

  final OcrScanResult scanResult;
  final BoxFit fit;
  final ValueChanged<OcrAnnotatedLine> onLineTap;
  final String? selectedLineId;
  final String? speakingText;
  final TransliterationMode mode;
  final double bottomReservedHeight;

  @override
  Widget build(BuildContext context) {
    if (scanResult.lines.isEmpty ||
        scanResult.imageSize.width <= 0 ||
        scanResult.imageSize.height <= 0) {
      return const SizedBox.shrink();
    }

    return LayoutBuilder(
      builder: (context, constraints) {
        final viewport = constraints.biggest;
        if (viewport.isEmpty) return const SizedBox.shrink();

        final imgW = scanResult.imageSize.width;
        final imgH = scanResult.imageSize.height;

        final scale = fit == BoxFit.cover
            ? math.max(viewport.width / imgW, viewport.height / imgH)
            : math.min(viewport.width / imgW, viewport.height / imgH);

        final offsetX = (viewport.width - imgW * scale) / 2;
        final offsetY = (viewport.height - imgH * scale) / 2;

        Rect mapRect(Rect box) {
          return Rect.fromLTRB(
            box.left * scale + offsetX,
            box.top * scale + offsetY,
            box.right * scale + offsetX,
            box.bottom * scale + offsetY,
          );
        }

        return Stack(
          clipBehavior: Clip.hardEdge,
          children: [
            for (final line in scanResult.lines)
              ..._buildOverlayForLine(
                context: context,
                line: line,
                mappedRect: mapRect(line.boundingBox),
                viewport: viewport,
              ),
          ],
        );
      },
    );
  }

  List<Widget> _buildOverlayForLine({
    required BuildContext context,
    required OcrAnnotatedLine line,
    required Rect mappedRect,
    required Size viewport,
  }) {
    // Skip boxes completely outside the visible viewport.
    if (mappedRect.right < 0 ||
        mappedRect.left > viewport.width ||
        mappedRect.bottom < 0 ||
        mappedRect.top > viewport.height) {
      return const <Widget>[];
    }

    final pronunciation = line.transliteration.formattedPronunciation(
      mode: mode,
    );
    if (pronunciation.isEmpty) return const <Widget>[];

    final isSelected = selectedLineId == line.id;
    final isSpeaking = speakingText == line.text ||
        speakingText == line.transliteration.processedText;

    final clampedBoxLeft = mappedRect.left
        .clamp(0.0, math.max(0.0, viewport.width - 8.0))
        .toDouble();
    final clampedBoxTop = mappedRect.top
        .clamp(0.0, math.max(0.0, viewport.height - 8.0))
        .toDouble();
    final boxWidth = mappedRect.width
        .clamp(24.0, math.max(24.0, viewport.width - clampedBoxLeft))
        .toDouble();
    final boxHeight = mappedRect.height
        .clamp(18.0, math.max(18.0, viewport.height - clampedBoxTop))
        .toDouble();

    // Place the pronunciation badge directly above the detected text box,
    // clamping safely inside visible bounds above the bottom control bar.
    final maxPillTop =
        math.max(6.0, viewport.height - bottomReservedHeight - 32.0);
    final pillTop = (clampedBoxTop - 30.0).clamp(6.0, maxPillTop).toDouble();
    final pillLeft = clampedBoxLeft
        .clamp(6.0, math.max(6.0, viewport.width - 140.0))
        .toDouble();
    final maxPillWidth = math.max(110.0, viewport.width - pillLeft - 8.0);

    return <Widget>[
      // Translucent highlight box over the recognized Chinese text region
      Positioned(
        left: clampedBoxLeft,
        top: clampedBoxTop,
        width: boxWidth,
        height: boxHeight,
        child: GestureDetector(
          onTap: () => onLineTap(line),
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 140),
            decoration: BoxDecoration(
              color: (isSelected || isSpeaking)
                  ? const Color(0x55F59E0B)
                  : const Color(0x280D9488),
              border: Border.all(
                color: (isSelected || isSpeaking)
                    ? const Color(0xFFFBBF24)
                    : const Color(0xCC2DD4BF),
                width: (isSelected || isSpeaking) ? 2.0 : 1.2,
              ),
              borderRadius: BorderRadius.circular(5),
            ),
          ),
        ),
      ),

      // Floating Cantonese Mandarin-Pinyin pronunciation pill above the text
      Positioned(
        left: pillLeft,
        top: pillTop,
        child: ConstrainedBox(
          constraints: BoxConstraints(maxWidth: maxPillWidth),
          child: GestureDetector(
            onTap: () => onLineTap(line),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
              decoration: BoxDecoration(
                color: (isSelected || isSpeaking)
                    ? const Color(0xF00F766E)
                    : const Color(0xE0111827),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(
                  color: (isSelected || isSpeaking)
                      ? const Color(0xFFFDE68A)
                      : const Color(0x66FFFFFF),
                  width: 1,
                ),
                boxShadow: const [
                  BoxShadow(
                    color: Color(0x55000000),
                    blurRadius: 6,
                    offset: Offset(0, 2),
                  ),
                ],
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (isSpeaking) ...[
                    const Icon(
                      Icons.volume_up_rounded,
                      size: 13,
                      color: Color(0xFFFDE68A),
                    ),
                    const SizedBox(width: 4),
                  ],
                  Flexible(
                    child: Text(
                      pronunciation,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: Color(0xFFFDE68A),
                        fontSize: 12.5,
                        fontWeight: FontWeight.w700,
                        letterSpacing: 0.15,
                        height: 1.2,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    ];
  }
}
