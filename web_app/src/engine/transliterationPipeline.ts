import type { CantoneseG2pTrie } from './g2pTrie.ts';
import { stripJyutpingTone } from './jyutpingCodec.ts';
import type { JyutpingToMandarinPinyinMapper } from './syllableMapper.ts';
import type {
  PreprocessStage,
  TextPreprocessor,
  TransliterationResult,
  TransliterationToken,
} from './types.ts';

export class CantoneseTransliterationPipeline {
  readonly g2pTrie: CantoneseG2pTrie;
  readonly syllableMapper: JyutpingToMandarinPinyinMapper;
  readonly preprocessor: TextPreprocessor;

  constructor(opts: {
    g2pTrie: CantoneseG2pTrie;
    syllableMapper: JyutpingToMandarinPinyinMapper;
    preprocessor: TextPreprocessor;
  }) {
    this.g2pTrie = opts.g2pTrie;
    this.syllableMapper = opts.syllableMapper;
    this.preprocessor = opts.preprocessor;
  }

  transliterateSync(
    input: string,
    enablePreprocessing = true,
  ): TransliterationResult {
    const outcome = enablePreprocessing
      ? this.preprocessor.preprocessSync(input)
      : { text: input, stage: input.trim() ? 'passthrough' as PreprocessStage : 'empty' as PreprocessStage };
    return this.runLocalStages(input, outcome.text, outcome.stage);
  }

  async transliterate(
    input: string,
    enablePreprocessing = true,
  ): Promise<TransliterationResult> {
    const outcome = enablePreprocessing
      ? await this.preprocessor.preprocess(input)
      : { text: input, stage: input.trim() ? 'passthrough' as PreprocessStage : 'empty' as PreprocessStage };
    return this.runLocalStages(input, outcome.text, outcome.stage);
  }

  private runLocalStages(
    sourceText: string,
    processedText: string,
    stage: PreprocessStage,
  ): TransliterationResult {
    if (!processedText) {
      return { sourceText, processedText, tokens: [], stage };
    }

    const matches = this.g2pTrie.convert(processedText);
    const tokens: TransliterationToken[] = matches.map((match) => {
      if (match.jyutping === null) {
        return {
          character: match.character,
          isCjk: false,
          phraseGroupId: match.phraseGroupId,
        };
      }
      const toneless = stripJyutpingTone(match.jyutping);
      const mandarinPinyin = this.syllableMapper.mapJyutping(toneless);
      return {
        character: match.character,
        isCjk: true,
        jyutping: match.jyutping,
        tonelessJyutping: toneless,
        mandarinPinyin,
        phraseGroupId: match.phraseGroupId,
      };
    });

    return { sourceText, processedText, tokens, stage };
  }
}
