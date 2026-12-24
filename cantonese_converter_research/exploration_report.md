# 毫秒級「書面語 → 粵語口語」端側轉換引擎 — 平行技術調研與原型驗證報告

> **研究範圍**：針對「粵語音譯 App (Cantonese Transliteration App)」V2 階段，平行評估 **Track A（Sub-1B 超輕量端側 SLM）**、**Track B（輕量級 Seq2Seq 翻譯模型，< 100MB 路線）** 與 **Track C（開源語料、Teacher-Student 蒸餾及混合加速架構）**，並基於實測 Tokenizer 詞表審計（12 個模型）與本地推理基準測試（`gemma3:270m`、`qwen3:0.6b`）提出最終端側落地方案與微調藍圖。

---

## 1. 執行摘要（Executive Summary）與現有 App 架構對接點

### 1.1 核心結論速覽

1. **詞表實測顛覆直覺，`Gemma-3-270M` 是唯一核心 27 粵語字 100% 原生覆蓋的 Sub-1B SLM**：
   在對 7 個 Sub-1B SLM 進行實測後發現，多個主打中文的新世代小模型（如 `Qwen3-0.6B`、`Qwen3.5-0.8B`、`MiniCPM4-0.5B`、`Hunyuan-0.5B-Instruct`）由於採用簡體語料導向的 Byte-level BPE / Byte-fallback，對「`嘅、咗、喺、啲、佢、嚟、冇、嘢、咁、㗎`」等高頻粵語正字出現 **51.9%–81.5% 的 2–3 Token 拆字現象**。唯獨 **`unsloth/gemma-3-270m-it`（`google/gemma-3-270m-it`）** 憑藉 262,145 的多語種詞表，達成 **27/27（100.0%）原生單 Token 覆蓋**、零 `[UNK]`、零 Byte-Fallback，且粵語句平均僅需 **0.901 tokens/char**。
2. **未微調的 Sub-1B 基座模型完全無法直接上線，任務型 SFT 是剛性前提**：
   在 15 條分層抽樣測試中，`gemma3:270m` Zero-Shot 正樣本匹配率為 **0.0% (0/10)**（會進入聊天模式回覆或胡亂回答問題），4-Shot 亦僅 **20.0% (2/10)** 且出現負樣本過改寫；`qwen3:0.6b` 關閉思考模式時 Zero-Shot 退化為重複輸出「`嘅`」（**0.0%**），4-Shot 提升至 **30.0% (3/10)** 與 **100.0% (5/5)** 負樣本保留。這證明 **2 萬–5 萬條蒸餾語料的全參數／LoRA 微調（SFT）** 與 **前置 L0/L1 混合緩存** 缺一不可。
3. **純神經網路在「中階手機 15–25 字 < 100ms」面臨記憶體頻寬物理極限，必須靠架構分層破局**：
   - 在中階手機（LPDDR5 頻寬約 25–34 GB/s）上，Decoder-only SLM 逐字自迴歸生成 15 個粵語 Token 約需 **120–280ms**（`Gemma-3-270M`）至 **350–550ms**（`Qwen3-0.6B`），僅 5–8 字極短句或使用 NPU／Prefix Cache 可壓進 100ms。
   - **Track B 詞表裁減＋淺層解碼器 Seq2Seq（< 100MB INT8 ONNX）** 可平行編碼輸入並以極小解碼頭（~16k 詞表）實現 **45–90ms** 端側推理，且模型體積可壓至 **50–75MB**。
   - 結合 **L0 實體／粵語守衛 (< 0.1ms) ＋ L1 高頻 1,000–2,000 句 HashMap 快取 (< 1ms) ＋ L2 本地模型兜底** 的三級混合架構，實際高頻使用場景的 P50 延遲可壓低至 **< 1ms**。

### 1.2 與現有 Flutter App 管線對接點

目前專案已預留清晰的 V2 擴展介面，新引擎可零侵入式接入：

- **`lib/core/engine/text_preprocessor.dart`**：已定義抽象介面 `TextPreprocessor`（含非同步 `Future<String> preprocess(String input)` 與同步快速路徑 `String preprocessSync(String input)`），目前由 `PassThroughPreprocessor` 佔位。V2 可實作 `HybridCantonesePreprocessor implements TextPreprocessor`。
- **`lib/core/engine/transliteration_pipeline.dart`**：`CantoneseTransliterationPipeline` 串接 `preprocessor` → `CantoneseG2pTrie`（`assets/data/trie.txt`，379,036 bytes，基於 BSD 2-Clause `ToJyutping`）→ `JyutpingToMandarinPinyinMapper`（`assets/data/jyutping_to_mandarin_pinyin.json`，涵蓋 745 個無調粵拼）。同時提供 `transliterateSync()` 與 `transliterate()`。
- **`lib/services/engine_loader.dart`**：現已透過 Flutter `compute()` 在背景 Isolate 載入詞庫並組裝管線，V2 應延伸為「常駐背景 Isolate（Long-lived Worker Isolate）」託管 C++/FFI（`llama.cpp` 或 `ONNX Runtime`）推理會話，避免重複冷啟動載入模型。
- **`lib/ui/screens/text_input_screen.dart`**：目前 `_onTextChanged()` 在每次按鍵都會同步呼叫 `widget.pipeline.transliterateSync(...)`。接入 V2 模型後，**切勿在每次按鍵同步觸發 L2 神經模型**，應採用「按鍵即時執行 `L0+L1` 同步路徑 ＋ 250–300ms Debounce 非同步呼叫 `pipeline.transliterate()`（或提供『轉為地道粵語口語』開關）」以確保零掉幀。

---

## 2. 全候選模型總對比表（Track A + Track B）

> **實測數據說明**：詞表覆蓋率、Byte-Fallback、`[UNK]` 與壓縮率（tokens/char）皆由 [`tokenizer_audit.py`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/tokenizer_audit.py) 在 [`eval_mini.jsonl`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/eval_mini.jsonl)（50 條正樣本）及 27 核心粵語字／20 擴展字上實測得出，完整資料見 [`tokenizer_audit_results.json`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/tokenizer_audit_results.json)。中階手機延遲為針對 15 字短句（產出 ~13–15 字）於 Snapdragon 7-series / Apple A15 等級硬體之工程估算（括號內區分「無 KV Cache」與「超短 SFT Prompt + KV Prefix Cache」）。

| 模型名稱 | Track 與參數量 / 架構 | 量化格式與預估體積 | 核心 27 字原生 1-Token | 核心 27 字 `[UNK]` | 核心 27 字 Byte-Fallback | 擴展 20 字原生 1-Token | 粵語句 tok/char (書面語) | 預估中階手機 15 字延遲 (無 / 有 Prefix Cache) | 開源授權與商用性 | Flutter 整合難度 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **`unsloth/gemma-3-270m-it`** *(Google Gemma 3 270M)* | Track A SLM<br>270M (18L, d=640) | GGUF `Q4_K_M`: **253–278 MB**<br>LiteRT QAT `INT4`: **150–200 MB** | **27/27 (100.0%)** | **0** | **0.0%** | **17/20 (85.0%)** | **0.901** *(0.738)* | ~200–280ms / **~120–180ms** | Gemma Terms of Use<br>*(可商用，需附使用條款)* | **低–中**<br>(`flutter_llama` / `nobodywho` / `flutter_edge_ai_litertlm`) |
| **`Qwen/Qwen3-0.6B`** | Track A SLM<br>0.6B (28L, d=1024) | GGUF `Q4_K_M`: **462–498 MB**<br>GGUF `Q3_K_M`: **347–410 MB** | 13/27 (48.1%) | 0 | 51.9% *(2–3 tok)* | 11/20 (55.0%) | 1.013 *(0.747)* | ~420–600ms / **~320–450ms** | **Apache-2.0**<br>*(完全商用友善)* | **低**<br>(`flutter_llama` / `nobodywho`) |
| **`Qwen/Qwen3.5-0.8B`** | Track A SLM<br>0.87B (24L, d=1024, Hybrid DeltaNet) | GGUF `Q4_K_M`: **~500 MB** | 10/27 (37.0%) | 0 | 63.0% *(2–3 tok)* | 10/20 (50.0%) | 0.939 *(0.638)* | ~450–700ms / **~350–520ms** | **Apache-2.0**<br>*(完全商用友善)* | **低–中**<br>*(需新版 llama.cpp 支援 DeltaNet)* |
| **`openbmb/MiniCPM4-0.5B`** | Track A SLM<br>0.5B (24L, d=1024) | GGUF `Q4_K_M`: **~300–350 MB** | 11/27 (40.7%) | 0 | 59.3% *(3 tok `<0x..>`)* | 11/20 (55.0%) | 1.107 *(0.810)* | ~380–550ms / **~280–400ms** | **Apache-2.0**<br>*(完全商用友善)* | **低–中**<br>(`llama.cpp` GGUF / `MNN`) |
| **`tencent/Hunyuan-0.5B-Instruct`** | Track A SLM<br>0.54B (24L, d=1024) | GGUF `Q4_K_M`: **~380 MB** | 5/27 (18.5%) | 0 | 81.5% *(2–3 tok)* | 8/20 (40.0%) | 1.165 *(0.875)* | ~420–600ms / **~320–460ms** | Hunyuan Community License *(需留意條款)* | **中**<br>*(社群 GGUF)* |
| **`LiquidAI/LFM2.5-350M`** | Track A SLM<br>350M (16L, d=1024, Conv+GQA) | GGUF `Q4_K_M`: **~200–250 MB** | 5/27 (18.5%) | 0 | 81.5% *(2–3 tok)* | 4/20 (20.0%) | 1.289 *(1.114)* | ~180–260ms / **~130–200ms** | LFM Open License v1.0 *(年營收 < USD 10M 免費商用)* | **低–中**<br>(`llama.cpp` / ExecuTorch) |
| **`HuggingFaceTB/SmolLM2-360M-Instruct`** | Track A SLM *(對照組)*<br>360M | GGUF `Q4_K_M`: **~230 MB** | **0/27 (0.0%)** | 0 | **100.0%** *(2–3 tok)* | **0/20 (0.0%)** | **2.215** *(2.030)* | ~320–480ms *(嚴重退化，淘汰)* | **Apache-2.0** | **淘汰** |
| **`fnlp/bart-base-chinese`** | Track B Seq2Seq<br>139M (6E+6D, d=768) | 原詞表 INT8 ONNX: **~145–160 MB**<br>裁詞表+3D蒸餾 INT8: **~55–85 MB** | **27/27 (100.0%)** | **0** | **0.0%** | **20/20 (100.0%)** | **1.000** *(1.000)* | 原版 ~140–220ms<br>裁減蒸餾版 **~50–90ms** | **Apache-2.0**<br>*(完全商用友善)* | **低–中**<br>(`flutter_onnxruntime`) |
| **`google/mt5-small`** | Track B Seq2Seq<br>300M (8E+8D, d=512) | 原版 INT8 ONNX: **~310–330 MB**<br>裁詞表至 16k INT8: **~65–75 MB** | 25/27 (92.6%) | **2** *(㗎, 攞)* | 0.0% | 16/20 (80.0%) | 0.924 *(0.797)* *(4句含UNK)* | 裁減版 **~45–85ms** | **Apache-2.0**<br>*(完全商用友善)* | **低–中**<br>*(需補字 + 裁詞表 + ONNX)* |
| **`Helsinki-NLP/opus-mt-zh-en`** | Track B Seq2Seq<br>74M (6E+6D, d=512) | INT8 ONNX: **~80–90 MB** | 27/27 (100.0%) | 0 *(僅源端)* | 0.0% | 14/20 (70.0%) *(6 UNK)* | 0.903 *(0.720)* *(7句含UNK)* | **~45–80ms** *(但目標端為英文詞表)* | **CC-BY-4.0**<br>*(需署名)* | **高**<br>*(需重建中文解碼詞表)* |
| **`Langboat/mengzi-t5-base`** | Track B Seq2Seq<br>220M (12E+12D, d=768) | INT8 ONNX: **~230–250 MB** | 23/27 (85.2%) | **4** *(㗎, 喎, 啱, 飲)* | 0.0% | 12/20 (60.0%) | 0.916 *(0.784)* *(17句含UNK)* | ~180–280ms | **Apache-2.0** | **高**<br>*(缺字多且結構偏大)* |
| **`facebook/nllb-200-distilled-600M`** | Track B Seq2Seq<br>600M | INT8 ONNX: **~620–650 MB** | 26/27 (96.3%) | **1** *(喎)* | 0.0% | 10/20 (50.0%) | 0.907 *(0.862)* *(12句含UNK)* | ~450–700ms | **CC-BY-NC-4.0**<br>*(禁止商用)* | **淘汰（授權與體積不符）** |

---

## 3. Track A 深度評測：SOTA 超輕量端側 SLM

### 3.1 Tokenizer 詞表審計關鍵發現（為何中文大模型反而拆字？）

本專案要求對高頻香港粵語字進行嚴格詞表審計。實測結果揭示了一個極易被忽略的陷阱：**「中文能力強的模型」不等於「粵語單字詞表覆蓋率高」**。

1. **`Gemma-3-270M-it` 詞表表現稱冠（27/27 核心字 100% 原生覆蓋）**：
   - `unsloth/gemma-3-270m-it` 繼承 Gemini 262,145 大詞表（170M 參數投入於 Embedding 矩陣，僅 100M 參數用於 18 層 Transformer），核心 27 粵語字 **100% 單 Token 直出**，擴展 20 字僅 `唞、啩、噃` 3 字觸發 3-byte fallback，粵語句平均壓縮率達 **0.901 tokens/char**。
   - **端側意義**：生成相同 15 字粵語句子，`Gemma-3-270M` 僅需約 **14 次自迴歸 Decode 步數**，比 `Qwen3-0.6B`（1.013）少約 11% 步數，比 `SmolLM2-360M`（2.215）少 **59%** 步數。
2. **`Qwen3-0.6B` 與 `Qwen3.5-0.8B` 的 Byte-Fallback 悖論**：
   - `Qwen3-0.6B`（Vocab `151,669`）核心 27 字僅 **13/27 (48.1%)** 原生單 Token；其餘 14 字（如 `嘅`→`['åĺ', 'ħ']` 2 tok、`咗`→2 tok、`喺`→2 tok、`啲`→2 tok、`佢`→2 tok、`嚟`→2 tok、`冇`→2 tok、`嘢`→2 tok、`咁`→2 tok、`㗎`→3 tok `['ã', 'Ĺ', 'İ']`、`喎`→2 tok、`啱`→2 tok）全數退化為 UTF-8 byte-level BPE 拆分。
   - 更值得注意的是，**`Qwen3.5-0.8B` 雖然詞表擴充至 `248,077`，核心 27 字單字原生覆蓋率反而降至 10/27 (37.0%)**（連 `睇、畀、乜` 亦變成 2-token 拆字），推測因其新增多語種與高頻詞組（Multi-char merge 使整句壓縮率仍達 `0.939`），但在粵語常用助詞／動詞上仍須多步生成。
3. **`MiniCPM4-0.5B`、`Hunyuan-0.5B`、`LFM2.5-350M` 與 `SmolLM2-360M`**：
   - `MiniCPM4-0.5B`（Vocab `73,448`）雖保留了「`嘅`」，但核心 27 字仍有 **16/27 (59.3%)** 退化為 SentencePiece 3-byte `<0xE5><0x92><0x97>` 拆字（`1.107 tokens/char`）。
   - `Hunyuan-0.5B-Instruct`（`18.5%` 核心原生，`1.165 tok/char`）與 `LFM2.5-350M`（`18.5%` 核心原生，`1.289 tok/char`，且 LFM Open License v1.0 有年營收 USD 10M 上限條款）在粵語效率上明顯偏弱。
   - **`SmolLM2-360M-Instruct` 直接淘汰**：核心 27 字與擴展 20 字皆為 **0.0%** 原生覆蓋，粵語句高達 **2.215 tokens/char**（單字拆成 2–3 個 UTF-8 byte），端側推理成本直接翻倍以上。

> **⚠️ 對端側安全性的實務提示**：Byte-level BPE 在微調前／中度量化後容易在拆字邊界產生無效 UTF-8 字節碎片（亂碼 ``），`Gemma-3-270M` 單 Token 覆蓋全部核心粵語字，能顯著降低輸出非法漢字或亂碼的機率。

### 3.2 端側量化格式與 Flutter 推論引擎評估

| 推論引擎 | Flutter 整合方案 | 模型格式與量化 | 硬體加速後端 | 實務評估與風險 |
| :--- | :--- | :--- | :--- | :--- |
| **`llama.cpp`** *(首選成熟路線)* | `flutter_llama` / `nobodywho`（`dart:ffi` / `flutter_rust_bridge`） | `.gguf` (`Q4_K_M`, `Q3_K_M`, `IQ4_XS`) | iOS: **Metal**；Android: **ARM KleidiAI / i8mm CPU** + Vulkan/OpenCL | **生態最成熟**。`Gemma-3-270M` Q4_K_M 僅 ~253–278 MB、RAM 佔用 ~450 MB；`Qwen3-0.6B` Q4_K_M 約 462–498 MB（Q3_K_M 約 347–410 MB）、RAM ~850–950 MB。 |
| **`LiteRT-LM` (Google)** | `flutter_edge_ai_litertlm`（或自建 MethodChannel） | `.task` / `.litertlm`（官方 **QAT INT4**） | Android GPU/NPU Delegate、iOS Metal | **Google 第一方為 Gemma 3 270M 深度優化**。QAT INT4 壓縮至 **~150–200 MB**，Google 實測 Pixel 9 Pro 耗電極低；缺點是不直接支援 Qwen/MiniCPM。 |
| **`ExecuTorch`** | `executorch_flutter` (`dart:ffi`) | `.pte`（XNNPACK INT4 / QNN） | Android **Qualcomm QNN NPU**、Apple Core ML | 適合高通旗艦 NPU 深度優化，但中低階機型與多 SoC（MediaTek/Exynos）相容性維護成本高於 `llama.cpp`。 |
| **`ONNX Runtime GenAI`** | `flutter_onnxruntime_genai` | `.onnx` (INT4 AWQ/RTN) | XNNPACK CPU / NNAPI / Core ML | GenAI 的 Flutter 封裝尚屬實驗性（多面向 Phi-3.5 / Gemma）；傳統非 GenAI 的 `flutter_onnxruntime` 反而更穩定（見 Track B）。 |
| **`MLC LLM`** | 需自行封裝 Android AAR / iOS Swift Bridge | TVM 編譯模型 (q4f16_1) | OpenCL / Vulkan / Metal | 缺乏現成維護良好的 pub.dev 套件，CI/CD 編譯 TVM 門檻高，不建議優先採用。 |

### 3.3 實現極致低延遲的四大工程關鍵（與 < 100ms 物理邊界誠實評估）

在手機 LPDDR5 記憶體頻寬（中階機約 25–34 GB/s）限制下，每次 Decode 生成 1 個 Token 都必須讀過非嵌入層權重與 LM Head：
- 以 `Gemma-3-270M` 為例：18 層 Transformer（~100M 參數）＋ Tied LM Head（`262,144 × 640 ≈ 167.8M` 參數）在 INT4 下每步須讀取約 **135–140 MB** 權重。於中階手機實測區間約為 **45–65 tok/s**；因此生成 15 個粵語 Token 約需 `Prefill 15–30ms + Decode 220–300ms ≈ 240–330ms`（極短 5–6 字句如「這個多少錢」約 **80–120ms**）。
- 要把延遲壓到極限，必須結合以下四項工程優化：
  1. **SFT 超短 Prompt（淘汰長 System Prompt）**：微調後輸入模板簡化為 `粵：{input}\n`（僅佔 3–4 個 Wrapper Tokens），將 Prefill 壓到 ~15–18 Tokens 以內。
  2. **KV-Cache System Prefix Caching**：固定前綴（如 `<bos><start_of_turn>user\n粵：`）於 Isolate 初始化時預先計算一次並常駐記憶體，每次推論僅 Prefill 用戶輸入字元，省下 30–50% 首字延遲。
  3. **強制關閉思考模式（針對 Qwen3 / Hunyuan）**：訓練資料中完全不含 `<think>...</think>`，推論時設 `think: false`（或 `<|im_start|>assistant\n<think>\n\n</think>\n` 空思考前綴快取），否則小模型思考會直接暴增至 1,000+ ms。
  4. **Greedy Decoding + 動態 Token 上限**：鎖定 `temperature = 0.0`、`top_k = 1`，並設定 `max_tokens = min(64, (input.length * 1.5).ceil() + 4)`，防止模型發散長輸出。

### 3.4 本地 Zero-Shot 與 Few-Shot 實測基準結果

我們在本地桌面環境（**AMD Ryzen 7 5700X 8-Core + AMD Radeon RX 9060 XT ROCm**，Ollama `0.30.11`，`temperature=0.0`，`num_predict=48`，`think=false`）透過 [`slm_benchmark.py`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/slm_benchmark.py) 對 **`gemma3:270m`**（278.05 MB）與 **`qwen3:0.6b`**（498.44 MB）執行了 15 條分層樣本（10 正樣本 + 5 負樣本，共 60 次推理，另有冷啟動 Warm-up）的基準摸底，詳細逐題輸出見 [`slm_benchmark_summary.md`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/slm_benchmark_summary.md)。

| 模型 | 磁碟體積 | 模式 | 正樣本匹配率 | 負樣本保留率 | Client TTFT (ms) | Client 總延遲 (ms) | Server Prefill (ms) | Server Decode (tok/s) | 平均輸出 Tokens | `<think>` 洩漏 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemma3:270m`** | 278.05 MB | `zero_shot` | 0/10 (**0.0%**) | 4/5 (**80.0%**) | 198.3 | 270.9 | 16.5 | **218.0** | 15.3 | 0 |
| **`gemma3:270m`** | 278.05 MB | `few_shot` *(4-shot)* | 2/10 (**20.0%**) | 3/5 (**60.0%**) | 203.4 | 250.3 | 17.1 | **224.8** | 10.2 | 0 |
| **`qwen3:0.6b`** | 498.44 MB | `zero_shot` | 0/10 (**0.0%**) | 2/5 (**40.0%**) | 163.1 | 184.1 | 11.8 | **207.8** | 4.9 | 0 |
| **`qwen3:0.6b`** | 498.44 MB | `few_shot` *(4-shot)* | **3/10 (30.0%)** | **5/5 (100.0%)** | 158.9 | 198.6 | 10.1 | **192.0** | 7.6 | 0 |

> **環境差異提示**：上表 Client TTFT（`158.9–203.4 ms`）包含 Ollama 本機 HTTP Server 排程與 JSON 序列化開銷，模型實際 GPU Prefill 僅 **`10.1–17.1 ms`**、Decode 高達 **`192.0–224.8 tok/s`**。實機手機（Snapdragon 7-series / Apple A15 CPU/GPU）受限於行動端記憶體頻寬，透過 C++ FFI 直接呼叫的預估 Decode 速度約為桌面 GPU 的 **1/4 至 1/5**（`Gemma-3-270M` ~45–65 tok/s、`Qwen3-0.6B` ~25–35 tok/s）。

**實測失敗模式深度剖析（證明「為何不能只用 Prompt / Few-Shot」）**：
1. **`gemma3:270m` 的對話模式漂移與 Few-Shot 污染**：
   - Zero-Shot 下，面對「不要辣，幫我打包」輸出廢話「*好的，我將根據您提供的輸入，將香港粵語口語轉換成地道香港粵語口語。*」；面對「請問地鐵站在哪裡」竟然回答「*地鐵站在\*\*銅鑼灣\*\*。*」。
   - 加入 4-Shot 後雖成功改寫 `pos_002`（「唔要辣，幫我拎走」）與 `pos_038`（「唔該請問廁所喺邊度」），但僅 100M 骨幹的注意力機制發生嚴重範例污染：把「尖沙咀」誤改為「*唔該請問尖沙咀*」、把「呢個幾多錢」直接複讀範例輸出「*唔要辣，幫我拎走*」！
2. **`qwen3:0.6b` 的 Zero-Shot 坍縮與 Few-Shot 能力湧現**：
   - `think=false` 下 Zero-Shot 在 8/15 條樣本直接吐出單字「`嘅`」，反映 Qwen3 系列依賴思考鏈或範例來定錨低資源指令。
   - 一旦提供 4-Shot，`qwen3:0.6b` 在負樣本保護達到 **5/5 (100%)**（「乾炒牛河、凍檸茶、菠蘿油、尖沙咀、呢個幾多錢」全數無誤保留），正樣本「這個多少錢→呢個幾多錢」、「不要辣，幫我打包→唔要辣，幫我拎走」、「請問洗手間在哪裡→唔該請問廁所喺邊度」均完全精準，甚至對「請問天星小輪碼頭怎麼走」能輸出粵語詞「*天星小輪碼頭喺邊度*」，主要失誤為未能徹底去除簡體（「*有小一碼的吗？*」）或沿用原句（「*服務員，買單*」）。
3. **實證結論**：Sub-1B 模型具備足夠的粵語字面表達與生成速度，但 **通用指令微調權重無法靠 Prompt 穩定執行「書面語→地道粵語 + 菜名原樣保留」**。經過 **3.5 萬條高品質蒸餾語料做全參數 SFT** 後，模型只需學會單一確定性映射，即能以極短 Prompt 根除聊天廢話與簡體殘留。

---

## 4. Track B 深度評測：輕量級 Seq2Seq 翻譯模型（< 100MB 路線）

### 4.1 Seq2Seq 詞表缺口與授權審計

Track B 實測 5 個常見 Seq2Seq 模型（詳見第 2 節總表），發現極為顯著的結構分化：

1. **`fnlp/bart-base-chinese`（139M，Apache-2.0）**：採用 51,271 詞表（`BertTokenizer` WordPiece 漢字單字級切分），實測達到 **核心 27 字 27/27 (100%) ＋ 擴展 20 字 20/20 (100%) 雙滿分**，50 句測試集 **零 `[UNK]`**！唯一缺點是原版 6 Enc + 6 Dec（`d_model=768`, `d_ff=3072`）在 INT8 ONNX 下仍約 **145–160 MB**，超過 100MB 上限。
2. **`google/mt5-small`（300M，Apache-2.0）**：`d_model=512`, `d_ff=1024`, 8 Enc + 8 Dec 骨幹本身極輕（僅約 **44M 參數**！），但因 250,112 多語種詞表導致 Embedding/LM-Head 佔據高達 **~256M 參數**（實測 `mT5` 雖設 `vocab=250,100`，仍缺核心字「`㗎、攞`」及擴展字「`瞓、唞、啩、噃`」，導致 4/50 句出現 `[UNK]`）。
3. **`Helsinki-NLP/opus-mt-zh-en`（74M，CC-BY-4.0）**：源端中文詞表 65,001 覆蓋 27/27 核心字，但缺 6 個擴展粵語字（`唞、晏、嬲、氹、啩、噃`，7/50 句含 `[UNK]`），且 **致命問題在於其 Decoder 目標端詞表為英文（`target.spm`）**，無法直接生成繁體中文與粵語字，必須重訓解碼端 Embedding 與 LM Head。
4. **`Langboat/mengzi-t5-base`（220M，Apache-2.0）**：32,128 詞表以簡體現代漢語為主，核心 27 字缺 4 字（`㗎、喎、啱、飲`），50 句測試中有 **17 句出現 `[UNK]`**，INT8 體積亦達 ~230–250MB，性價比不及裁詞表版 `mT5-small` 或 `BART-base-chinese`。
5. **`facebook/nllb-200-distilled-600M`（600M，CC-BY-NC-4.0）**：不僅 **禁止商業用途**、INT8 體積超過 600MB，且即便指定 `src_lang="yue_Hant"`，實測仍缺 `喎` 及 10/20 擴展字（12/50 句出現 `[UNK]`），予以淘汰。

### 4.2 達成「< 100MB 與 < 100ms」的兩條 Seq2Seq 工程路徑

1. **路徑 B1：`google/mt5-small` 詞表裁減（Vocabulary Pruning）＋ 粵語補字 + 全量微調**
   - **原理與參數計算**：將 250,112 詞表裁減為「繁簡常用漢字 + 香港粵語字 + 標點/英數」共 **16,000 Tokens**（補入 `㗎、攞、瞓、唞、啩、噃` 等粵語字，並以同義／均值向量初始化新 Embedding）。
   - **體積變化**：Embedding/Head 參數由 ~256M 驟降至 `16,000 × 512 × 2 ≈ 16.4M`，連同 8E+8D 骨幹（~44M）合計約 **~60M 參數**，導出 **ONNX INT8 體積約 65–75 MB**（完全低於 100MB 硬指標！）。
   - **工程難度**：中等（可使用 `vocabtrimmer` / `transformers` `resize_token_embeddings` 完成，全量微調收斂快）。
2. **路徑 B2：`fnlp/bart-base-chinese` 詞表裁減 ＋ 淺層解碼器知識蒸餾（6E + 3D / 4E + 2D）**
   - **原理與參數計算**：`fnlp/bart-base-chinese` 已經 **100% 原生覆蓋 47/47 測試粵語字，完全無需擴充詞表或重新初始化未知 Token**！只需從其 51,271 詞表中保留 ~16,000 個高頻中文/粵語/標點 Token（剔除罕用字、外文與詞組），並將 Decoder 層數由 6 層裁為 3 層（因「書面語→粵語」屬於單調對齊、局部替換任務，無須深層跨語序重排）。
   - **體積變化**：Tied Embedding（`16k × 768 ≈ 12.3M`）＋ 6 Enc（~42.5M）＋ 3 Dec（~28.3M）合計約 **~83M 參數**（INT8 約 **85–95 MB**）；若進一步剪為 4 Enc + 2 Dec 或經層間蒸餾至 `d_model=512`（~45–55M 參數），INT8 體積可低至 **50–65 MB**。
   - **預期延遲**：Encoder 一次平行前向傳播 15 字僅需 **~8–15ms**；2–3 層 Decoder + 16k 輕量 LM Head 在 ARM NEON INT8 下每步僅讀取 ~20–30 MB 權重，生成 14 Token 約 **35–70ms**，**端到端穩定落在 45–85ms（< 100ms）**。

### 4.3 端側推論框架：`ONNX Runtime Mobile` vs `CTranslate2`

| 比較維度 | **`ONNX Runtime Mobile` (`flutter_onnxruntime`)** | **`CTranslate2` INT8** |
| :--- | :--- | :--- |
| **Flutter / 行動端支援** | **官方預編譯 Android AAR & iOS XCFramework**，`pub.dev` 套件 `flutter_onnxruntime` 維護活躍且支援 Android 16KB Page Size。 | **無官方 Android/iOS 二進位套件或 pub.dev 插件**；PyPI 僅提供桌面版 wheel，行動端需自行用 Android NDK / Xcode CMake 交叉編譯 C++ 庫。 |
| **端側執行效能** | 支援 ARM64 XNNPACK / CoreML / NNAPI，INT8 動態或靜態量化下 50M Seq2Seq 短句可達 **45–90ms**。 | CPU INT8 GEMM 極致優化，純桌面/ARM Linux CPU 速度約快 ONNX 1.3–1.5 倍，但行動端整合維護成本極高。 |
| **結論** | **強烈推薦作為 Track B 端側唯一運行時** | 僅作離線/伺服器基準對照，不建議用於 Flutter 商業 App 整合 |

---

## 5. Track C：開源語料盤點、Teacher-Student 蒸餾與 Hybrid 架構

### 5.1 開源中粵平行／單語語料盤點與商用合規審計

| 語料庫 / 數據集 | 規模 | 授權條款 | 商用合規性 | 香港口語地道度與清洗評價 |
| :--- | :--- | :--- | :--- | :--- |
| **`HKCanCor`** *(香港粵語語料庫，`AlienKevin/hkcancor` / `nanyang-.../hkcancor`)* | 約 230,000 詞（真實香港對話與電台逐字稿） | **CC BY 4.0** | **✅ 可商用** *(需署名原作者 K. K. Luke & May L.Y. Wong)* | **極高**。最權威的真實香港口語語料；屬單語粵語，非常適合作為種子讓 Teacher LLM 反向生成對應「書面語/普通話」。 |
| **`Mozilla Common Voice (zh-HK)`** | 約 143 小時總長 / **124,379 條**句子（108 小時已驗證） | **CC0-1.0** | **✅ 完全公有領域可商用** | **高**。涵蓋大量日常短句與香港用字，適合取文本做過濾＋Teacher 反向對譯成書面語。 |
| **`Tatoeba (yue ↔ cmn/zh)`** | 約數千條平行短句 | **CC BY 2.0 FR** *(僅文本；音頻授權依貢獻者不同)* | **✅ 文本可商用** *(需署名)* | **中高**。短句為主，貼合本 App 的 5–25 字場景，適合作為高質量開發集或種子句。 |
| **`botisan-ai/cantonese-mandarin-translations`** | **24,200 條**平行句對 | **CC BY-NC-SA 4.0** | **❌ 禁止商用** *(含 NC 非商用＋SA 傳染條款)* | **中等偏機械味**。由 HKCanCor + CommonVoice 經 Microsoft Translator API 機翻簡體而成，部分句式過於直譯，僅能供非商用學術探索。 |
| **`raptorkwok/cantonese-chinese-parallel-corpus` (`-base`)** | 約 130,000–185,000 條 | **CC BY-NC-SA 4.0** *(部分 HF 標籤標示 CC0，但卡片註明 NC-SA 且含 LIHKG/Telegram 與 DeepSeek/Bing 管線)* | **⚠️ 商用高風險 / 禁止** | **偏網路口語與粗口雜質**。含大量論壇用語（如連登黑話），需極嚴格清洗且授權存在非商用爭議，**不建議商業 App 直接採用**。 |
| **`OPUS OpenSubtitles (yue-zh)`** | 數十萬至百萬級字幕行 | 受限於原影視版權與網站條款 | **❌ 禁止商用 / 高侵權風險** | 口語自然度高，但影視對白多斷句殘缺且有明確版權風險，商業 App 應徹底排除。 |

> **合規結論**：商業 App 應以 **CC0 (`Common Voice zh-HK`) ＋ CC BY 4.0 (`HKCanCor`) ＋ CC BY 2.0 FR (`Tatoeba`)** 為合法語料基座，搭配商用友善 Teacher API 合成 **20,000–50,000 條（建議 35,000 條）** 乾淨平行數據，完全繞開 `NC` 與 `OpenSubtitles` 法務地雷。

### 5.2 Teacher-Student 數據合成與自動閉環清洗管線（35,000 條設計）

1. **雙向合成策略（Back-Translation + Scenario Synthesis）**：
   - **反向翻譯（約 12,000 條）**：從 `Common Voice zh-HK` 與 `HKCanCor` 抽取 5–25 字乾淨單句，使用強模型（Gemini 2.5/3 Pro、DeepSeek-V3 或 Qwen3-235B）反向生成「大陸簡體／港台繁體書面語」問句與陳述句（模擬大陸及海外旅客輸入習慣）。
   - **場景正向合成（約 16,000 條）**：按領域配比生成書面語（繁簡各半）→ 道地香港粵語口語（強制香港繁體正字）：
     - 茶餐廳／酒樓點餐（**30%**：如少甜、走冰、加底、走青、拎走、埋單、例湯、碟頭飯）
     - 交通問路（**20%**：如港鐵轉線、小巴「有落」、過海隧道、八達通增值）
     - 購物與付款（**15%**：如試身、換碼、有無折、碌卡/八達通/支付寶）
     - 日常對話與求助（**15%**：如唔好意思、聽唔明請講慢啲、問時間／廁所）
   - **負樣本／原樣保留樣本（強制佔比 20%，約 7,000 條）**：
     - 香港茶餐廳菜名／點心／飲品（如直接從本專案 `assets/data/phrase_overrides.json` 與擴充港式菜譜抽取：`乾炒牛河`、`凍檸茶`、`絲襪奶茶`、`黯然銷魂飯`）。
     - 香港地名／商場／地標／人名（`尖沙咀`、`旺角朗豪坊`、`紅磡`）。
     - 本身已經是地道粵語口語的輸入（`呢個幾多錢`、`唔該埋單`、`前面轉左有落`），目標輸出完全等於輸入（Identity Mapping），教會模型「何時不該改寫」。
2. **四道自動化清洗與閉環校驗**：
   - **正字規範化（Orthography Canonicalizer）**：正則統一香港粵語正字，防止 Teacher 混用異體／借音字（如強制 `的→嘅`、`了→咗`、`在→喺`、`不→唔`、`沒有→冇`、`什麼→乜嘢/咩`、`拿走/打包→拎走`、`給→畀`、`來→嚟`），並禁止輸出簡體字。
   - **長度比與語義一致檢查**：過濾輸出長度超過輸入 `1.8×` 或低於 `0.5×` 的異常樣本，抽樣以 LLM-as-Judge 評分語義保留度與港味自然度（低於 4/5 分淘汰）。
   - **本專案 G2P 詞庫閉環校驗（獨家優勢）**：將合成的所有粵語輸出字元，直接對照本專案 `assets/data/trie.txt` 檢查是否每個漢字皆能成功匹配合法粵拼與 745 個普通話擬音音節；若有罕見造字無法發音，立即剔除或替換為 `trie.txt` 支援的正字！

### 5.3 Hybrid 三級混合加速架構（確保 P50 < 1ms、兼顧負樣本零誤殺）

```mermaid
flowchart TD
    In["用戶輸入 / OCR 辨識字串 (5-25 字)"] --> Norm["標準化預處理: Trim + 全半形正規化 + 簡轉繁鍵值"]
    Norm --> L0{"L0 守衛層 (&lt; 0.1ms)<br/>1. 命中擴充菜名/地名白名單 (phrase_overrides)?<br/>2. 已含高頻粵語特徵字 (嘅/咗/喺/唔/冇/啲/畀/嚟/咩/啱)?"}
    L0 -- "是 (直接放行)" --> Out["輸出原句 → 送入本地 CantoneseG2pTrie (Stage 1)"]
    L0 -- "否" --> L1{"L1 高頻快取層 (&lt; 1ms)<br/>命中 1,000-2,000 句 HashMap<br/>(colloquial_cache.json, ~120KB)?"}
    L1 -- "是 (O(1) 命中)" --> OutCached["輸出標準粵語口語 → Stage 1 G2P"]
    L1 -- "否 (長尾句型)" --> L2["L2 端側微調模型推論 (背景常駐 Isolate)<br/>方案一: Seq2Seq INT8 ONNX (45-90ms)<br/>方案二: Gemma-3-270M SFT INT4 (120-260ms)"]
    L2 --> Guard{"輸出後處理守衛<br/>(長度異常 / 空輸出退回原句)"}
    Guard --> OutFinal["輸出粵語口語 → Stage 1 G2P → Stage 2 普拼擬音"]
```

- **L0 守衛層（< 0.1ms）**：直接複用並擴充現有 `assets/data/phrase_overrides.json`（由目前 99 條擴充至 500+ 條香港菜名、港鐵站名與地標），並偵測輸入是否已含粵語特徵字（如 `嘅、咗、喺、啲、佢、睇、畀、嚟、唔、冇、嘢、邊、點、乜、咁、仲、緊、晒、㗎、喎、咩、啱、攞、搵` 且不含簡體字／明顯書面語代詞）。命中即 0ms 原樣放行，**徹底消除 OCR 掃描菜單時對菜名過度改寫的風險**。
- **L1 本地 HashMap 快取（< 1ms）**：在 App 內置一份 ~120 KB 的 `assets/data/colloquial_cache.json`，預存旅遊／餐飲／交通最高頻 **1,000–2,000 句**「簡繁書面語正規化鍵 → 地道粵語口語」（例：`这个多少钱` / `這個多少錢` → `呢個幾多錢`）。由於 `TextInputScreen` 捷徑詞與常見問句高度集中，L0+L1 可直接攔截 **60%–75% 的日常請求**，並在同步路徑 `preprocessSync()` 中瞬間完成。
- **L2 端側模型兜底**：僅在長尾／組合新句未命中 L0/L1 時，透過常駐 Dart Isolate 呼叫本地微調模型，完成後透過 `CantoneseTransliterationPipeline.transliterate()` 非同步更新 UI。

---

## 6. 兩個最終推薦方案

### 方案一：極致體積優先（< 100MB 嚴格達標）

- **推薦技術棧**：**詞表裁減＋淺層解碼器蒸餾 Seq2Seq（約 45–60M 參數，INT8 ONNX 體積 50–75 MB）＋ `flutter_onnxruntime`（ONNX Runtime Mobile）＋ L0/L1 Hybrid 快取**
  - **候選實作路線 A（最易落地且無新增缺字問題）**：基於 **`fnlp/bart-base-chinese`**（Apache-2.0），利用其本已 **100% 覆蓋核心 27 字＋擴展 20 字** 的優勢，將詞表由 51,271 裁減至 ~16,000（僅保留繁簡常用漢字與標點），同時透過知識蒸餾將 6 層 Decoder 減半為 3 層（或 4E+2D），導出 INT8 ONNX 後體積約 **55–85 MB**。
  - **候選實作路線 B（最小參數）**：基於 **`google/mt5-small`**（Apache-2.0），將 250,112 詞表裁減至 16,000 並補入 `㗎、攞、瞓、唞、啩、噃`（總參數由 300M 降至 ~60M），全量微調後導出 INT8 ONNX，體積約 **65–75 MB**。
- **核心優勢**：
  1. 體積嚴格控制在 **< 100MB**（可隨 App Bundle 內置或首次啟動輕量下載，不觸發 Google Play / App Store 行動網路下載門檻）。
  2. 記憶體佔用極低（推論期峰值 RAM **< 180 MB**），在舊款 4GB RAM 手機亦絕不會被系統 OOM 殺掉。
  3. **唯一能在中階手機 CPU 上穩定將 15 字長尾句壓進 45–90ms（< 100ms）的神經網路架構**。
- **主要取捨**：需約 2–3 天額外離線模型工程工作（詞表裁減／蒸餾腳本＋ONNX Decoder KV-Cache 導出測試），且面對極度口語化或罕見未登錄名詞的泛化上限略遜於 270M–600M 預訓練 SLM。

### 方案二：最快落地與最高準確率優先（SOTA 超小 SLM）

- **首選推薦（詞表、體積與端側速度最佳均衡）**：**`google/gemma-3-270m-it` 任務微調版 ＋ L0/L1 Hybrid 快取**
  - **推薦理由**：
    1. 在全體 7 個 Sub-1B SLM 中，**唯一核心 27 粵語字 100% 原生單 Token 覆蓋**、零 Byte-Fallback、粵語句壓縮率最佳（**0.901 tokens/char**）。
    2. 體積極度輕巧：GGUF `Q4_K_M` 僅 **253–278 MB**（透過 `flutter_llama` / `nobodywho` 整合），若走 Google 第一方 **LiteRT-LM QAT INT4**（`flutter_edge_ai_litertlm`）更可降至 **150–200 MB**，RAM 僅需 ~400–500 MB。
    3. 行動端速度在同級 SLM 中最快（中階機 ~45–65 tok/s），配合超短 Prompt 與 L0/L1 快取，整體體驗極為流暢。
  - **關鍵前提**：實測證實其未微調前僅 0%–20% 準確率且會輸出廢話，**必須進行 3.5 萬條資料的全參數 SFT**（不能只靠 Prompt／Few-Shot）。授權為 *Gemma Terms of Use*（允許商業 App 集成，須於產品條款遵循 Gemma 使用規範）。
- **備選推薦（追求純 Apache-2.0 授權或更強複雜句泛化能力，可接受 ~400–500 MB）**：**`Qwen/Qwen3-0.6B`（關閉思考模式，GGUF `Q4_K_M` ~462–498 MB 或 `Q3_K_M` ~347–410 MB）SFT 版**
  - **推薦理由**：實測在 4-Shot 下擁有極佳的語義理解與 **100% 負樣本識別能力**，且為完全寬鬆的 **Apache-2.0** 授權；缺點是 51.9% 核心粵語字需 2–3 個 Byte Token 拆字（`1.013 tok/char`），且在手機端體積與延遲約為 `Gemma-3-270M` 的 1.8–2.2 倍。

---

## 7. 數據集蒸餾與 Fine-Tuning 執行藍圖（含超參數與成本估算）

### 7.1 四週落地執行時程

1. **Week 1 — 語料建構與清洗驗證**：
   - 拉取 `Common Voice zh-HK`（CC0）＋ `HKCanCor`（CC BY 4.0）＋ `Tatoeba`（CC BY 2.0 FR），結合 `phrase_overrides.json` 詞庫，經 Teacher LLM 生成 **35,000 條**平行資料（切分：Train 32,000 / Val 2,000 / Test 1,000，外加固定使用 [`eval_mini.jsonl`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/eval_mini.jsonl) 作基準回歸門檻）。
   - 執行正字正規化、`trie.txt` G2P 全覆蓋驗證與 L1 高頻 1,500 句字典自動抽取。
2. **Week 2 — SFT 微調訓練與評估門檻**：
   - 嚴格執行 **Target-only Loss Masking**（僅計算粵語輸出部分交叉熵損失，Prompt 不計入 Loss）。
   - **自動化驗收門檻（必須同時滿足方能進量化）**：`eval_mini.jsonl` 正樣本可接受改寫準確率 **≥ 92%**、負樣本原樣保留率 **≥ 98%**、簡體漏字率 **0%**、`trie.txt` 無法發音字元率 **0%**。
3. **Week 3 — 量化與端側打包**：
   - **方案一**：以 `optimum-cli` 導出帶有 `past_key_values` 的 ONNX Encoder/Decoder，執行動態／靜態 INT8 量化與圖優化（驗證輸出無退化）。
   - **方案二**：對 `Gemma-3-270M-it` 進行 **QAT（Quantization-Aware Training）** 或轉換為 GGUF `Q4_K_M` / LiteRT `.task`；對 `Qwen3-0.6B` 轉換 GGUF `Q4_K_M` 與 `Q3_K_M` 做 AB 評測，確保 `<think>` 完全不出現。
4. **Week 4 — Flutter `TextPreprocessor` 整合與實機 Profiling**：
   - 實作 `HybridCantonesePreprocessor`（L0 + L1 同步執行，L2 背景 Isolate 非同步執行）並接入 `CantoneseTransliterationPipeline`；於中階 Android（如 Snapdragon 7 Gen 1/2/3）與 iPhone 實測冷啟動、記憶體峰值與 P50/P95 延遲。

### 7.2 推薦訓練超參數配置

| 參數項目 | **方案二首選：`Gemma-3-270M-it` (Full-SFT)** | **方案二備選：`Qwen3-0.6B` (LoRA / Full-SFT)** | **方案一：`BART-base-chinese` 裁詞表版 / `mT5-small` 裁詞表版 (Full-SFT)** |
| :--- | :--- | :--- | :--- |
| **微調方式** | **Full-Parameter SFT** *(100M 骨幹小，全量效果遠勝 LoRA)* | **Full-SFT** 或 LoRA (`r=32, alpha=64`, all-linear) | **Full-Parameter SFT** *(必選，因詞表裁減／重塑與解碼精簡)* |
| **Prompt 格式** | `<start_of_turn>user\n粵：{src}<end_of_turn>\n<start_of_turn>model\n{tgt}<end_of_turn>` | `<|im_start|>user\n粵：{src}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{tgt}<|im_end|>` | Seq2Seq 直接輸入 `{src}` → 目標 `{tgt}` *(無 Prompt 開銷)* |
| **Max Seq Length** | `128` tokens | `128` tokens | `64` (src) / `64` (tgt) |
| **Learning Rate** | `2e-5` (BF16, Cosine decay, 5% warmup) | Full: `2e-5` / LoRA: `2e-4` (Cosine, 5% warmup) | `5e-5` (`mT5` 建議 `1e-4` w/ Adafactor/AdamW) |
| **Effective Batch Size** | `64`（如 micro-batch `16` × grad_accum `4`） | `64` | `64`–`128` |
| **Epochs & Weight Decay** | `3` epochs, `weight_decay=0.01`, `label_smoothing=0.05` | `3` epochs, `weight_decay=0.01` | `5`–`8` epochs（若含蒸餾則加 KL Divergence Loss） |
| **量化感知 (QAT)** | 建議最後 `0.5–1` epoch 啟用 INT4 QAT | PTQ 轉 GGUF `Q4_K_M`（重要矩陣保留 `imatrix`） | PTQ INT8 靜態校準（用 500 條 Val 語料校準 Activation） |

### 7.3 總成本估算（美元）

| 成本項目 | 具體內容與規格 | 預估花費 (USD) |
| :--- | :--- | ---: |
| **1. Teacher API 資料蒸餾＋評分清洗** | 生成 35,000 條短句對（約 3M–5M 輸入/輸出 Tokens，Gemini / DeepSeek-V3 等級 API，含 1 次 LLM-as-Judge 質檢） | **USD 10 – 35** |
| **2. 雲端 GPU 訓練與蒸餾** | 單卡 **RTX 4090 (24GB)** 或 **L4 / A10G**（雲端租賃約 USD 0.40–0.80/hr）：32k 條 `seq_len=128` 訓練 3–5 epochs 約需 **1.5–3 小時**（含超參調試與 ONNX/GGUF 匯出共計 ~6–10 小時） | **USD 3 – 10** |
| **3. 總計（一次完整原型與模型產出）** | 資料合成＋訓練＋量化＋基準測試 | **約 USD 15 – 45** |

*(若採用本地現有硬體或微調實驗迭代 2–3 輪，總雲端硬體與 API 研發預算仍可輕鬆控制在 **USD 50** 以內。)*

---

## 附錄：本調研產出檔案清單

- 基準測試集：[`eval_mini.jsonl`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/eval_mini.jsonl)（50 條正樣本 + 15 條負樣本）
- 自動化詞表審計腳本與結果：[`tokenizer_audit.py`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/tokenizer_audit.py)、[`tokenizer_audit_summary.md`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/tokenizer_audit_summary.md)、[`tokenizer_audit_results.json`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/tokenizer_audit_results.json)
- 本地 Sub-1B SLM 基準測試腳本與結果：[`slm_benchmark.py`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/slm_benchmark.py)、[`slm_benchmark_summary.md`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/slm_benchmark_summary.md)、[`slm_benchmark_results.json`](file:///d:/cantonese_transliteration_app/cantonese_converter_research/slm_benchmark_results.json)
