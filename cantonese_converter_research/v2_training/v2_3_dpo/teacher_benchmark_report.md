# Cantonese Teacher Model Benchmark Report (`sctsvr1`)

**Date:** 2026-12-25  
**Dataset:** `eval_mini.jsonl` (65 items: 50 Mandarin-to-HK-Cantonese positives, 15 already-Cantonese / proper-noun negatives)  
**Server:** HKMU `sctsvr1` (4 × NVIDIA A800 80GB PCIe = 320 GB VRAM, 1.0 TB RAM)  
**Raw results:** [`teacher_benchmark_results.json`](./teacher_benchmark_results.json)

## 1. Models & Serving Setup

| Tag | Model ID | Format / Quant | Backend | Disk Footprint | Download Time |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `qwen3.8_27b` | `Qwen/Qwen3.8-27B` | BF16 (`safetensors`) | HF `transformers` | ~52 GB | — |
| `qwen4_35b_a3b` | `unsloth/Qwen4-35B-A3B-GGUF:Q8_0` | GGUF `Q8_0` (2 shards) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 55.9 GB | 577.5 s (~9.6 min) |
| `deepseek_v4_1_flash_1214` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL` | GGUF `UD-Q2_K_XL` (7 shards incl. Engram) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 311.8 GB | 3,051.9 s (~50.9 min) |

> **Compatibility note:** `transformers 5.20.2` did not recognize `model_type: qwen4_moe` when attempting direct BF16 loading of `Qwen/Qwen4-35B-A3B`. Both `Qwen4-35B-A3B` and `DeepSeek-V4.1-Flash-1214` ran reliably through `llama.cpp` `HEAD` compiled with CUDA `sm_80` (including native `llama-kv-cache-dsv4.cpp` support) via `llama-server`.

## 2. Quantitative Results

All G2P and polarity checks used `G2PValidator` (`trie.txt` + `phrase_overrides.json` + `jyutping_to_mandarin_pinyin.json`) and deterministic polarity rules (`l1_l2_deterministic_rules.json`). Because `sacrebleu`'s default `chrF++` (`word_order=2`) treats unspaced CJK sentences as a single token, clean character-only CJK `chrF` (`char_order=6, word_order=0, beta=2.0`) is reported alongside the logged `chrF++`.

| Model | Exact / Variant (`n=50`) | Clean CJK `chrF` (c6,w0) | Logged `chrF++` | Neg Preserved (norm / verbatim) | Simp Leak (raw → post) | G2P Fail | Polarity Flip | Latency p50 / mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deepseek_v4_1_flash_1214`** | **13/50 (26.0%)** | **66.19** | **59.88** | **100.0%** (15/15) | 1 → 0 | 0 | 0 | 342.0 ms / 350.1 ms |
| `qwen4_35b_a3b` | 5/50 (10.0%) | 57.17 | 49.87 | 100.0% (14/15)* | 1 → 0 | 0 | 0 | **231.3 ms / 229.3 ms** |
| `qwen3.8_27b` | 6/50 (12.0%) | 45.82 | 40.13 | 100.0% (15/15) | 1 → 0 | 0 | 0 | 1,143.2 ms / 1,166.0 ms |

\* `qwen4_35b_a3b` inserted a comma on `neg_014` (`唔該埋單` → `唔該，埋單`), passing normalized negative preservation but altering punctuation verbatim.

### Simplified-Character Flag Analysis (`simp_raw=1`)

All three models had **zero true simplified-character leaks**. The single `simp_raw` hit on every model was Cantonese colloquial aspect/tentative marker **`吓`** (`haa5`), which `OpenCC`/simplified-detection maps to `嚇` ("scare") during `safe_s2t`:

- `qwen3.8_27b`: `pos_049` (`傾吓偈` → `傾嚇偈`)
- `qwen4_35b_a3b`: `pos_049` (`傾吓偈` → `傾嚇偈`)
- `deepseek_v4_1_flash_1214`: `pos_029` (`試吓` → `試嚇`)

> **Actionable follow-up for `v2_3` DPO curation:** Protect HK colloquial `吓` (or map `吓` → `下` instead of `嚇`) inside `safe_s2t` before finalizing DPO pairs so curated references do not turn "try it" (`試吓`) into "try scaring" (`試嚇`).

## 3. Qualitative Side-by-Side Comparison

| ID | Input | Reference | `qwen3.8_27b` (BF16) | `qwen4_35b_a3b` (`Q8_0`) | `deepseek_v4_1_flash_1214` (`UD-Q2_K_XL`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pos_002` | 不要辣，幫我打包 | 唔要辣，幫我拎走 | 唔要辣，幫我打包 | 唔好辣，幫我打包 | 唔要辣，幫我包走 |
| `pos_003` | 服務員，買單 | 唔該，埋單 | 埋單 | 服務員，埋單 | **唔該，埋單** |
| `pos_004` | 一杯冰檸檬茶，少糖 | 一杯凍檸茶，少甜 | **一杯凍檸茶，少甜** | **一杯凍檸茶，少甜** | **一杯凍檸茶，少甜** |
| `pos_007` | 我想点两个菜和一碗米饭 | 我想叫兩個餸同一碗白飯 | 我想點兩個菜同埋一碗飯 | 我想叫兩個餸同一碗飯 | 我想叫兩個餸同一碗飯 |
| `pos_013` | 這道菜太鹹了，能換一盤嗎 | 呢味餸太鹹喇，可唔可以換過碟 | 呢道菜太鹹，可以換一碟嗎 | 呢道菜太鹹喇，可以換過一碟咩 | **呢碟餸太鹹喇，可唔可以換過一碟？** |
| `pos_018` | 司機，前面路口我要下車 | 司機，前面路口有落 | 司機，前面路口我要落車 | 司機，前面個路口我要落車 | 司機，前面個路口我要落車 |
| `pos_019` | 麻烦帮我开一下后备箱 | 唔該幫我開一開車尾箱 | 麻煩幫我開下尾閘 | 唔好意思，幫我開一開尾箱 | **唔該幫我開一開尾箱** |
| `pos_022` | 請問我的八達通在哪裡充值 | 請問張八達通喺邊度增值 | 請問我嘅八達通喺邊度加值 | 請問我張八達通喺邊度增值呀？ | **請問我張八達通喺邊度增值** |
| `pos_026` | 我想去香港國際機場，走紅磡隧道嗎 | 我想去香港國際機場，行唔行紅隧㗎 | 我想去香港國際機場，行紅磡隧道嗎 | 我想去機場，行紅磡隧道嘅嗎？ | 我想去香港國際機場，行紅磡隧道呀？ |
| `pos_029` | 我可以試穿一下這雙鞋子嗎 | 我可唔可以試下呢對鞋 | 我可以試下呢雙鞋嗎 | 我可以試下呢對波鞋嗎 | 我可唔可以試嚇呢對鞋呀 *(raw `試吓`)* |
| `pos_036` | 请问还有新的没有拆封的吗 | 請問仲有冇全新未拆嘅貨 | 請問仲有冇新嘅未拆封㗎 | 請問仲有冇全新未拆封嘅 | 請問仲有冇新嘅未拆封㗎？ |
| `pos_047` | 麻煩借過一下，我要出去 | 唔該借借，我要出去 | 唔好意思，借過下，我要出嚟 | 唔好意思，借過一下，我要出去 | **唔該借借，我要出去** |

### Qualitative Takeaways

- **`DeepSeek-V4.1-Flash-1214 (UD-Q2_K_XL)`** consistently picks authentic Hong Kong Cantonese lexical items and syntax (`唔該，埋單`, `呢碟餸`, `兩對筷子同一個匙羹`, `張八達通...增值`, `洗頭水...有冇折`, `唔該借借`, `走先喇`), whereas `Qwen3.8-27B` drifts into Mandarin/Taiwan phrasing (`點兩個菜`, `加值`, `洗髮水`, `尾閘`) and `Qwen4-35B-A3B` occasionally preserves written Mandarin (`服務員，埋單`, `轉乘`, `香菜`, `道菜`, `請給我一杯凍水`).
- Note that all three models missed the hyper-idiomatic minibus call `有落` (`pos_018`) and tunnel abbreviation `紅隧` (`pos_026`), meaning our gold rules/dictionary remain valuable alongside LLM teacher curation.

## 4. Recommendation & Disk Hygiene

- **Winner (Default Offline DPO Teacher):** **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL`** served via `llama-server` on `sctsvr1`. Highest exact/variant match (**26.0%**, 2.2× `Qwen3.8-27B` and 2.6× `Qwen4-35B-A3B`), highest clean CJK `chrF` (**66.19**), 15/15 verbatim negative preservation, and fast 342 ms median latency.
- **Fast Lightweight Runner-up:** **`unsloth/Qwen4-35B-A3B-GGUF:Q8_0`** (55.9 GB disk, 9.6 min download, 231 ms p50, 57.17 clean CJK `chrF`) — ideal for quick batch iterations when 312 GB of temporary disk is undesirable.
- **`01_pull_and_curate_dpo.py` updated:** Default `--teacher-model` set to `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL` with `chat_template_kwargs: {"enable_thinking": false}` support (and fallback) for OpenAI-compatible `llama-server` endpoints.
- **Disk hygiene verified:** Removed all temporary HF caches including deduplicated `huggingface_hub 2.8.0` `.cache/hf/blobs` after benchmarking. `/home/dwang/mick/cantonese_transliteration_app/.cache/hf` is **13 MB**, shared disk is back to **928 GB free** (91% used), and all 4 A800 GPUs are idle.
