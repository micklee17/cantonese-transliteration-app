# 粵語與中文 Tokenizer 審計實測結果 (Tokenizer Audit Summary)

- 測試核心粵語字數：**27 字** (`嘅、咗、喺、啲、佢、睇、畀、嚟、唔、冇、嘢、邊、點、乜、咁、仲、緊、晒、㗎、喎、咩、啱、攞、搵、講、食、飲`)
- 測試擴展口語字數：**20 字** (`嗰、呢、瞓、唞、晏、拎、企、傾、返、揀、嬲、氹、啩、囉、喇、嘞、噃、嘛、啫、咋`)
- 句子壓縮率測試集：`eval_mini.jsonl` 中 50 句書面語 (`input`) 與對應香港粵語口語 (`reference`)

## 總覽對比表

| 模型 | Track | 參數量 | Vocab Size | 核心27字原生1-Token覆蓋 | 核心27字Byte-Fallback | 核心27字[UNK] | 擴展20字原生覆蓋 | 粵語句 tokens/char | 書面語 tokens/char | 授權 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Qwen/Qwen3-0.6B` | Track A (SLM) | 0.6B | 151,669 | 13/27 (48.1%) | 14/27 (51.9%) | 0 | 11/20 (55.0%) | 1.013 (UNK:0句) | 0.747 | Apache-2.0 |
| `Qwen/Qwen3.5-0.8B` | Track A (SLM) | 0.87B | 248,077 | 10/27 (37.0%) | 17/27 (63.0%) | 0 | 10/20 (50.0%) | 0.939 (UNK:0句) | 0.638 | Apache-2.0 |
| `unsloth/gemma-3-270m-it` | Track A (SLM) | 270M | 262,145 | 27/27 (100.0%) | 0/27 (0.0%) | 0 | 17/20 (85.0%) | 0.901 (UNK:0句) | 0.738 | Gemma Terms of Use |
| `openbmb/MiniCPM4-0.5B` | Track A (SLM) | 0.5B | 73,448 | 11/27 (40.7%) | 16/27 (59.3%) | 0 | 11/20 (55.0%) | 1.107 (UNK:0句) | 0.810 | Apache-2.0 |
| `tencent/Hunyuan-0.5B-Instruct` | Track A (SLM) | 0.54B | 120,818 | 5/27 (18.5%) | 22/27 (81.5%) | 0 | 8/20 (40.0%) | 1.165 (UNK:0句) | 0.875 | Tencent Hunyuan Community License |
| `LiquidAI/LFM2.5-350M` | Track A (SLM) | 350M | 64,402 | 5/27 (18.5%) | 22/27 (81.5%) | 0 | 4/20 (20.0%) | 1.289 (UNK:0句) | 1.114 | LFM Open License v1.0 |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Track A (SLM) | 360M | 49,152 | 0/27 (0.0%) | 27/27 (100.0%) | 0 | 0/20 (0.0%) | 2.215 (UNK:0句) | 2.030 | Apache-2.0 |
| `Helsinki-NLP/opus-mt-zh-en` | Track B (Seq2Seq) | 74M | 65,001 | 27/27 (100.0%) | 0/27 (0.0%) | 0 | 14/20 (70.0%) | 0.903 (UNK:7句) | 0.720 | CC-BY-4.0 |
| `fnlp/bart-base-chinese` | Track B (Seq2Seq) | 139M | 51,271 | 27/27 (100.0%) | 0/27 (0.0%) | 0 | 20/20 (100.0%) | 1.000 (UNK:0句) | 1.000 | Apache-2.0 |
| `Langboat/mengzi-t5-base` | Track B (Seq2Seq) | 220M | 32,128 | 23/27 (85.2%) | 0/27 (0.0%) | 4 | 12/20 (60.0%) | 0.916 (UNK:17句) | 0.784 | Apache-2.0 |
| `google/mt5-small` | Track B (Seq2Seq) | 300M | 250,100 | 25/27 (92.6%) | 0/27 (0.0%) | 2 | 16/20 (80.0%) | 0.924 (UNK:4句) | 0.797 | Apache-2.0 |
| `facebook/nllb-200-distilled-600M` | Track B (Seq2Seq) | 600M | 256,204 | 26/27 (96.3%) | 0/27 (0.0%) | 1 | 10/20 (50.0%) | 0.907 (UNK:12句) | 0.862 | CC-BY-NC-4.0 |

## 各模型缺字與 Byte-Fallback 明細

### Qwen3-0.6B (`Qwen/Qwen3-0.6B`)
- Tokenizer 類別: `Qwen2Tokenizer`, Vocab Size: `151,669`, `unk_token`: `None`
- 核心27字 Byte-Fallback / 多Token拆分: 嘅(2 tok: ['åĺ', 'ħ']), 咗(2 tok: ['åĴ', 'Ĺ']), 喺(2 tok: ['åĸ', 'º']), 啲(2 tok: ['åķ', '²']), 佢(2 tok: ['ä½', '¢']), 嚟(2 tok: ['åļ', 'Ł']), 冇(2 tok: ['åĨ', 'ĩ']), 嘢(2 tok: ['åĺ', '¢']), 咁(2 tok: ['åĴ', 'ģ']), 㗎(3 tok: ['ã', 'Ĺ', 'İ']), 喎(2 tok: ['åĸ', 'İ']), 啱(2 tok: ['åķ', '±']) ... 共 14 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(2 tok), 瞓(2 tok), 唞(2 tok), 揀(2 tok), 嬲(2 tok), 氹(2 tok), 啩(2 tok), 囉(2 tok), 噃(2 tok)

### Qwen3.5-0.8B (`Qwen/Qwen3.5-0.8B`)
- Tokenizer 類別: `Qwen3_5Tokenizer`, Vocab Size: `248,077`, `unk_token`: `None`
- 核心27字 Byte-Fallback / 多Token拆分: 嘅(2 tok: ['åĺ', 'ħ']), 咗(2 tok: ['åĴ', 'Ĺ']), 喺(2 tok: ['åĸ', 'º']), 啲(2 tok: ['åķ', '²']), 佢(2 tok: ['ä½', '¢']), 睇(2 tok: ['çĿ', 'ĩ']), 畀(2 tok: ['çķ', 'Ģ']), 嚟(2 tok: ['åļ', 'Ł']), 嘢(2 tok: ['åĺ', '¢']), 乜(2 tok: ['ä¹', 'ľ']), 咁(2 tok: ['åĴ', 'ģ']), 㗎(3 tok: ['ã', 'Ĺ', 'İ']) ... 共 17 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(2 tok), 瞓(2 tok), 唞(2 tok), 揀(2 tok), 嬲(2 tok), 氹(2 tok), 啩(2 tok), 嘞(2 tok), 噃(2 tok), 啫(2 tok)

### Gemma-3-270M-it (`unsloth/gemma-3-270m-it`)
- Tokenizer 類別: `GemmaTokenizer`, Vocab Size: `262,145`, `unk_token`: `<unk>`
- 核心27字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**
- 擴展20字 Byte-Fallback / 多Token拆分: 唞(3 tok), 啩(3 tok), 噃(3 tok)

### MiniCPM4-0.5B (`openbmb/MiniCPM4-0.5B`)
- Tokenizer 類別: `LlamaTokenizer`, Vocab Size: `73,448`, `unk_token`: `<unk>`
- 核心27字 Byte-Fallback / 多Token拆分: 咗(3 tok: ['<0xE5>', '<0x92>', '<0x97>']), 喺(3 tok: ['<0xE5>', '<0x96>', '<0xBA>']), 啲(3 tok: ['<0xE5>', '<0x95>', '<0xB2>']), 佢(3 tok: ['<0xE4>', '<0xBD>', '<0xA2>']), 睇(3 tok: ['<0xE7>', '<0x9D>', '<0x87>']), 畀(3 tok: ['<0xE7>', '<0x95>', '<0x80>']), 嚟(3 tok: ['<0xE5>', '<0x9A>', '<0x9F>']), 冇(3 tok: ['<0xE5>', '<0x86>', '<0x87>']), 嘢(3 tok: ['<0xE5>', '<0x98>', '<0xA2>']), 乜(3 tok: ['<0xE4>', '<0xB9>', '<0x9C>']), 咁(3 tok: ['<0xE5>', '<0x92>', '<0x81>']), 㗎(3 tok: ['<0xE3>', '<0x97>', '<0x8E>']) ... 共 16 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(3 tok), 瞓(3 tok), 唞(3 tok), 嬲(3 tok), 啩(3 tok), 囉(3 tok), 嘞(3 tok), 噃(3 tok), 啫(3 tok)

### Hunyuan-0.5B-Instruct (`tencent/Hunyuan-0.5B-Instruct`)
- Tokenizer 類別: `TokenizersBackend`, Vocab Size: `120,818`, `unk_token`: `None`
- 核心27字 Byte-Fallback / 多Token拆分: 嘅(2 tok: ['åĺ', 'ħ']), 咗(2 tok: ['åĴ', 'Ĺ']), 喺(2 tok: ['åĸ', 'º']), 啲(2 tok: ['åķ', '²']), 佢(2 tok: ['ä½', '¢']), 睇(2 tok: ['çĿ', 'ĩ']), 畀(2 tok: ['çķ', 'Ģ']), 嚟(2 tok: ['åļ', 'Ł']), 唔(2 tok: ['åĶ', 'Ķ']), 冇(2 tok: ['åĨ', 'ĩ']), 嘢(2 tok: ['åĺ', '¢']), 邊(2 tok: ['éĤ', 'Ĭ']) ... 共 22 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(2 tok), 瞓(2 tok), 唞(2 tok), 傾(2 tok), 揀(2 tok), 嬲(2 tok), 氹(2 tok), 啩(2 tok), 囉(2 tok), 嘞(2 tok), 噃(2 tok), 啫(2 tok)

### LFM2.5-350M (`LiquidAI/LFM2.5-350M`)
- Tokenizer 類別: `TokenizersBackend`, Vocab Size: `64,402`, `unk_token`: `None`
- 核心27字 Byte-Fallback / 多Token拆分: 嘅(2 tok: ['åĺ', 'ħ']), 咗(2 tok: ['åĴ', 'Ĺ']), 喺(2 tok: ['åĸ', 'º']), 啲(2 tok: ['åķ', '²']), 佢(2 tok: ['ä½', '¢']), 睇(2 tok: ['çĿ', 'ĩ']), 畀(2 tok: ['çķ', 'Ģ']), 嚟(3 tok: ['å', 'ļ', 'Ł']), 唔(2 tok: ['åĶ', 'Ķ']), 冇(2 tok: ['åĨ', 'ĩ']), 嘢(2 tok: ['åĺ', '¢']), 邊(2 tok: ['éĤ', 'Ĭ']) ... 共 22 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(3 tok), 瞓(2 tok), 唞(2 tok), 晏(2 tok), 拎(2 tok), 揀(2 tok), 嬲(2 tok), 氹(2 tok), 啩(2 tok), 囉(2 tok), 喇(2 tok), 嘞(2 tok) ... 共 16 字

### SmolLM2-360M-Instruct (`HuggingFaceTB/SmolLM2-360M-Instruct`)
- Tokenizer 類別: `GPT2Tokenizer`, Vocab Size: `49,152`, `unk_token`: `<|endoftext|>`
- 核心27字 Byte-Fallback / 多Token拆分: 嘅(3 tok: ['å', 'ĺ', 'ħ']), 咗(3 tok: ['å', 'Ĵ', 'Ĺ']), 喺(3 tok: ['å', 'ĸ', 'º']), 啲(3 tok: ['å', 'ķ', '²']), 佢(2 tok: ['ä½', '¢']), 睇(3 tok: ['ç', 'Ŀ', 'ĩ']), 畀(3 tok: ['ç', 'ķ', 'Ģ']), 嚟(3 tok: ['å', 'ļ', 'Ł']), 唔(3 tok: ['å', 'Ķ', 'Ķ']), 冇(2 tok: ['åĨ', 'ĩ']), 嘢(3 tok: ['å', 'ĺ', '¢']), 邊(3 tok: ['é', 'Ĥ', 'Ĭ']) ... 共 27 字
- 擴展20字 Byte-Fallback / 多Token拆分: 嗰(3 tok), 呢(2 tok), 瞓(3 tok), 唞(3 tok), 晏(3 tok), 拎(2 tok), 企(2 tok), 傾(3 tok), 返(2 tok), 揀(2 tok), 嬲(3 tok), 氹(3 tok) ... 共 20 字

### Opus-MT-zh-en (MarianMT) (`Helsinki-NLP/opus-mt-zh-en`)
- Tokenizer 類別: `MarianTokenizer`, Vocab Size: `65,001`, `unk_token`: `<unk>`
- 核心27字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**
- 擴展20字 `[UNK]`: `唞、晏、嬲、氹、啩、噃`

### BART-base-chinese (`fnlp/bart-base-chinese`)
- Tokenizer 類別: `BertTokenizer`, Vocab Size: `51,271`, `unk_token`: `[UNK]`
- 核心27字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**
- 擴展20字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**

### Mengzi-T5-base (`Langboat/mengzi-t5-base`)
- Tokenizer 類別: `T5Tokenizer`, Vocab Size: `32,128`, `unk_token`: `<unk>`
- 核心27字 `[UNK]`: `㗎、喎、啱、飲`
- 擴展20字 `[UNK]`: `瞓、唞、傾、揀、嬲、啩、囉、噃`

### mT5-small (`google/mt5-small`)
- Tokenizer 類別: `T5Tokenizer`, Vocab Size: `250,100`, `unk_token`: `<unk>`
- 核心27字 `[UNK]`: `㗎、攞`
- 擴展20字 `[UNK]`: `瞓、唞、啩、噃`

### NLLB-200-distilled-600M (`facebook/nllb-200-distilled-600M`)
- Tokenizer 類別: `NllbTokenizer`, Vocab Size: `256,204`, `unk_token`: `<unk>`
- 核心27字 `[UNK]`: `喎`
- 擴展20字 `[UNK]`: `唞、晏、拎、嬲、氹、啩、囉、噃、啫、咋`
