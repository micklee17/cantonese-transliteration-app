import {
  annotationFor,
  type TransliterationMode,
  type TransliterationResult,
  type TransliterationToken,
} from '../engine/types.ts';

interface Props {
  result: TransliterationResult;
  mode?: TransliterationMode;
  highlightedText?: string | null;
  onPhraseTap?: (phraseText: string) => void;
  compact?: boolean;
}

function splitIntoLines(tokens: readonly TransliterationToken[]): TransliterationToken[][] {
  const lines: TransliterationToken[][] = [[]];
  for (const token of tokens) {
    if (token.character === '\n') {
      lines.push([]);
    } else {
      lines[lines.length - 1]!.push(token);
    }
  }
  return lines;
}

function groupPhrases(tokens: readonly TransliterationToken[]): TransliterationToken[][] {
  const groups: TransliterationToken[][] = [];
  for (const token of tokens) {
    const last = groups[groups.length - 1];
    if (
      last &&
      token.isCjk &&
      last[0]!.isCjk &&
      token.phraseGroupId === last[0]!.phraseGroupId
    ) {
      last.push(token);
    } else {
      groups.push([token]);
    }
  }
  return groups;
}

export function RubyTextView({
  result,
  mode = 'mandarinPinyin',
  highlightedText,
  onPhraseTap,
  compact = false,
}: Props) {
  const paragraphs = splitIntoLines(result.tokens);

  return (
    <div className="ruby-container">
      {paragraphs.map((lineTokens, lineIdx) => {
        const groups = groupPhrases(lineTokens);
        return (
          <div key={lineIdx} className={`ruby-line${compact ? ' compact' : ''}`}>
            {groups.map((group, gIdx) => {
              if (!group[0]!.isCjk) {
                const text = group.map((t) => t.character).join('');
                if (!text.trim()) {
                  return <span key={gIdx} style={{ width: compact ? 6 : 10, display: 'inline-block' }} />;
                }
                return (
                  <span key={gIdx} className="ruby-punct">
                    {text}
                  </span>
                );
              }

              const phraseText = group.map((t) => t.character).join('');
              const isHighlighted = highlightedText != null && highlightedText === phraseText;

              const content = group.map((token, tIdx) => (
                <span key={tIdx} className={`ruby-cell${compact ? ' compact' : ''}`}>
                  <span className="ruby-reading">{annotationFor(token, mode) ?? ''}</span>
                  <span className="ruby-char">{token.character}</span>
                </span>
              ));

              if (onPhraseTap) {
                return (
                  <button
                    key={gIdx}
                    type="button"
                    className={`ruby-phrase${isHighlighted ? ' highlighted' : ''}`}
                    onClick={() => onPhraseTap(phraseText)}
                  >
                    {content}
                  </button>
                );
              }

              return (
                <span key={gIdx} className={`ruby-phrase${isHighlighted ? ' highlighted' : ''}`}>
                  {content}
                </span>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}
