# Cantonese Teacher Model Benchmark Report (`sctsvr1`)

**Date:** 2026-12-25  
**Dataset:** `eval_mini.jsonl` (65 items: 50 Mandarin-to-HK-Cantonese positives, 15 already-Cantonese / proper-noun negatives)  
**Server:** HKMU `sctsvr1` (4 × NVIDIA A800 80GB PCIe = 320 GB VRAM, 1.0 TB RAM)  
**Raw results:** [`teacher_benchmark_results.json`](./teacher_benchmark_results.json)

## 1. Models & Serving Setup

| Tag | Model ID | Format / Quant | Backend | Disk Footprint | Download Time |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `deepseek_v4_1_flash_1214` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL` | GGUF `UD-Q2_K_XL` (7 shards incl. Engram) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 311.8 GB | 3,051.9 s (~50.9 min) |
| `deepseek_v4_1_gsq_rco_iq1_m` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M` | GGUF `IQ1_M` (1.75 bpw, 5 shards + `IQ4_NL` Engram) | `llama.cpp` CUDA `sm_80` (`llama-server --ple`) | ~216 GB | 2,174.4 s (~36.2 min) |
| `qwen4_35b_a3b` | `unsloth/Qwen4-35B-A3B-GGUF:Q8_0` | GGUF `Q8_0` (2 shards) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 55.9 GB | 577.5 s (~9.6 min) |
| `qwen3.8_27b` | `Qwen/Qwen3.8-27B` | BF16 (`safetensors`) | HF `transformers` | ~52 GB | — |

> **Compatibility note:** `transformers 5.20.2` did not recognize `model_type: qwen4_moe` when attempting direct BF16 loading of `Qwen/Qwen4-35B-A3B`. All GGUF models ran reliably through `llama.cpp` `HEAD` compiled with CUDA `sm_80` (including native `llama-kv-cache-dsv4.cpp` and `--ple` Engram loading).

## 2. Quantitative Results

All G2P and polarity checks used `G2PValidator` (`trie.txt` + `phrase_overrides.json` + `jyutping_to_mandarin_pinyin.json`) and deterministic polarity rules (`l1_l2_deterministic_rules.json`). Because `sacrebleu`'s default `chrF++` (`word_order=2`) treats unspaced CJK sentences as a single token, clean character-only CJK `chrF` (`char_order=6, word_order=0, beta=2.0`) is reported alongside the logged `chrF++`.

| Model | Exact / Variant (`n=50`) | Clean CJK `chrF` (c6,w0) | Logged `chrF++` | Neg Preserved (norm / verbatim) | Simp Leak (raw → post) | G2P Fail | Polarity Flip | Latency p50 / mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deepseek_v4_1_flash_1214` (`UD-Q2_K_XL`)** | **13/50 (26.0%)** | **66.19** | **59.88** | **100.0%** (15/15) | 1 → 0 | 0 | 0 | 342.0 ms / 350.1 ms |
| `qwen4_35b_a3b` (`Q8_0`) | 5/50 (10.0%) | 57.17 | 49.87 | 100.0% (14/15)* | 1 → 0 | 0 | 0 | **231.3 ms / 229.3 ms** |
| `deepseek_v4_1_gsq_rco_iq1_m` (`IQ1_M`) | 8/50 (16.0%) | 54.94 | 48.52 | 100.0% (15/15) | 2 → 0 | 0 | 0 | 292.1 ms / 300.6 ms |
| `qwen3.8_27b` (BF16) | 6/50 (12.0%) | 45.82 | 40.13 | 100.0% (15/15) | 1 → 0 | 0 | 0 | 1,143.2 ms / 1,166.0 ms |

\* `qwen4_35b_a3b` inserted a comma on `neg_014` (`唔該埋單` → `唔該，埋單`).

### Simplified-Character Flag Analysis (`simp_raw`)

All four models had **zero true simplified-character leaks**. Every `simp_raw` flag was Cantonese colloquial verbal marker **`吓`** (`haa5`), which `OpenCC`/`safe_s2t` converts to `嚇` ("scare"):

- `deepseek_v4_1_flash_1214`: `pos_029` (`試吓` → `試嚇`)
- `deepseek_v4_1_gsq_rco_iq1_m`: `pos_029` (`試穿吓` → `試穿嚇`), `pos_049` (`傾吓偈` → `傾嚇偈`)
- `qwen4_35b_a3b` & `qwen3.8_27b`: `pos_049` (`傾吓偈` → `傾嚇偈`)

`01_pull_and_curate_dpo.py` now maps `吓` → `下` on teacher outputs prior to `safe_s2t`.

## 3. DeepSeek Quantization Efficiency Trade-Off (`UD-Q2_K_XL` vs `GSQ-RCO IQ1_M`)

| ID | Input | Reference | `UD-Q2_K_XL` (311.8 GB) | `GSQ-RCO IQ1_M` (216 GB) |
| :--- | :--- | :--- | :--- | :--- |
| `pos_002` | 不要辣，幫我打包 | 唔要辣，幫我拎走 | 唔要辣，幫我包走 | 唔要辣，幫我打包 |
| `pos_003` | 服務員，買單 | 唔該，埋單 | **唔該，埋單** | 服務員，埋單 |
| `pos_007` | 我想点两个菜和一碗米饭 | 我想叫兩個餸同一碗白飯 | **我想叫兩個餸同一碗飯** | 我想點兩個菜同埋一碗飯 |
| `pos_013` | 這道菜太鹹了，能換一盤嗎 | 呢味餸太鹹喇，可唔可以換過碟 | **呢碟餸太鹹喇，可唔可以換過一碟？** | 呢道菜太鹹喇，可以換一碟嗎 |
| `pos_014` | 请给我两双筷子和一个勺子 | 唔該畀兩對筷子同一個匙羹我 | **唔該俾我兩對筷子同一個匙羹** | 畀我兩雙筷子同一個匙羹 |
| `pos_019` | 麻烦帮我开一下后备箱 | 唔該幫我開一開車尾箱 | **唔該幫我開一開尾箱** | 唔該幫我開一下尾箱 |
| `pos_022` | 請問我的八達通在哪裡充值 | 請問張八達通喺邊度增值 | **請問我張八達通喺邊度增值** | 請問我張八達通喺邊度充值 |
| `pos_033` | 这瓶洗发水现在打折吗 | 呢支洗頭水而家有冇折 | **呢支洗頭水而家有冇折** | 呢樽洗頭水而家係咪有折？ |
| `pos_050` | 如果沒什麼事，我就先回家了 | 如果冇乜嘢事，我就返屋企先喇 | **如果冇咩事，我就走先喇** | 如果冇咩事，我就先返屋企喇 |

### Key Takeaway
Although `ISTA-DASLab GSQ-RCO IQ1_M` (1.75 bpw) retains ~100% accuracy on English math/coding benchmarks (`AIME25`/`GPQA`), aggressive 1.75-bit compression **degrades low-resource colloquial Cantonese significantly** (−10.0 pts exact match, −11.25 CJK `chrF`, frequent fallback to Mandarin terms like `服務員`, `打包`, `充值`, `道菜`, `點兩個菜`) while only cutting median latency by 50 ms (292 ms vs 342 ms).

## 4. Available DeepSeek-V4.1-Flash-1214 Quants & Recommendation

| Quant Option | Size | Notes |
| :--- | ---: | :--- |
| `ISTA-DASLab GSQ-RCO IQ1_S / IQ1_M` | 214–232 GB | Too much Cantonese phrasing loss (`IQ1_M`: 54.94 `chrF`). |
| `ISTA-DASLab GSQ-RCO IQ2_XXS` | ~249 GB | Untested; likely close to 2-bit floor, saves ~62 GB vs `UD-Q2_K_XL`. |
| **`Unsloth UD-Q2_K_XL` (Recommended)** | **311.8 GB (334.8 GB repo)** | **Best verified Cantonese accuracy / efficiency sweet spot** (26.0% exact, 66.19 `chrF`, 342 ms p50; fits cleanly on 4×A800 320 GB with lazy Engram paging). |
| `Unsloth UD-IQ3_XXS / IQ3_S` | 395–424 GB | Potential marginal gain if extra VRAM/RAM offloading & download time are acceptable. |
| `Unsloth UD-Q3_K_XL / UD-Q4_K_XL / Q8_0` | 491–515 GB | Exceeds 320 GB VRAM; requires heavier CPU offload and ~80 min download. |

**Production recommendation:** Keep **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL`** as the offline DPO teacher on `sctsvr1`. For ultra-fast lightweight batches (<10 min download, 55.9 GB), use **`unsloth/Qwen4-35B-A3B-GGUF:Q8_0`** (57.17 `chrF`, 231 ms p50 — still higher `chrF` than `GSQ-RCO IQ1_M`!).

> **Curation safeguard:** When curating real telemetry events, avoid letting any LLM teacher overwrite gold rule hits (`stage in {"colloquialCache", "override"}`) so curated pairs only refine `localModel` / `passthrough` / `deterministic` outputs.
