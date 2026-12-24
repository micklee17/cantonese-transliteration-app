# Cantonese Teacher Model Benchmark Report (`sctsvr1`)

**Date:** 2026-12-25  
**Dataset:** `eval_mini.jsonl` (65 items: 50 Mandarin-to-HK-Cantonese positives, 15 already-Cantonese / proper-noun negatives)  
**Server:** HKMU `sctsvr1` (4 × NVIDIA A800 80GB PCIe = 320 GB VRAM, 1.0 TB RAM)  
**Raw results:** [`teacher_benchmark_results.json`](./teacher_benchmark_results.json)

## 1. Models & Serving Setup

| Tag | Model ID | Format / Quant | Backend | Disk Footprint | Download Time |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `deepseek_v4_1_flash_1214_q8_0` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:Q8_0` | GGUF `Q8_0` (9 shards: 284.7 GiB weights + 194.6 GiB Engram) | `llama.cpp` CUDA `sm_80` (`llama-server --lazy-mode auto`, 287.8 GiB VRAM) | 514.5 GB (479.2 GiB) | 4,859.7 s (~81.0 min) |
| `deepseek_v4_1_flash_1214` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL` | GGUF `UD-Q2_K_XL` (7 shards incl. Engram) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 311.8 GB | 3,051.9 s (~50.9 min) |
| `deepseek_v4_1_gsq_rco_iq1_m` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M` | GGUF `IQ1_M` (1.75 bpw, 5 shards + `IQ4_NL` Engram) | `llama.cpp` CUDA `sm_80` (`llama-server --ple`) | ~216 GB | 2,174.4 s (~36.2 min) |
| `qwen4_35b_a3b` | `unsloth/Qwen4-35B-A3B-GGUF:Q8_0` | GGUF `Q8_0` (2 shards) | `llama.cpp` CUDA `sm_80` (`llama-server`) | 55.9 GB | 577.5 s (~9.6 min) |
| `qwen3.8_27b` | `Qwen/Qwen3.8-27B` | BF16 (`safetensors`) | HF `transformers` | ~52 GB | — |

> **Compatibility & VRAM notes:**  
> - `transformers 5.20.2` did not recognize `model_type: qwen4_moe` when attempting direct BF16 loading of `Qwen/Qwen4-35B-A3B`. All GGUF models ran reliably through `llama.cpp` `HEAD` (`3eb48dc`) compiled with CUDA `sm_80` (including native `llama-kv-cache-dsv4.cpp` and `--lazy-mode auto` / `--ple` Engram loading).  
> - For `DeepSeek-V4.1-Flash-1214-GGUF:Q8_0`, shards 1–7 + 9 loaded directly into 4 × A800 VRAM (**GPU 0–3: 80.5 / 73.7 / 73.2 / 67.3 GiB = 287.8 GiB total**), while shard 8 (194.6 GiB Engram) streamed lazily via `mmap` under `--lazy-mode auto` at **~36.5 tok/s**.

## 2. Quantitative Results (`eval_mini.jsonl`, 65 items)

All G2P and polarity checks used `G2PValidator` (`trie.txt` + `phrase_overrides.json` + `jyutping_to_mandarin_pinyin.json`) and deterministic polarity rules (`l1_l2_deterministic_rules.json`). Because `sacrebleu`'s default `chrF++` (`word_order=2`) treats unspaced CJK sentences as a single token, clean character-only CJK `chrF` (`char_order=6, word_order=0, beta=2.0`) is reported alongside the logged `chrF++`.

| Model | Exact / Variant (`n=50`) | Clean CJK `chrF` (c6,w0) | Logged `chrF++` | Neg Preserved (norm / verbatim) | Simp Leak (raw → post) | G2P Fail | Polarity Flip | Latency p50 / mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deepseek_v4_1_flash_1214_q8_0` (`Q8_0`)** | 11/50 (22.0%) | **66.63** | 59.69 | **100.0%** (15/15) | **0 → 0** | 0 | 0 | 379.9 ms / 385.7 ms |
| **`deepseek_v4_1_flash_1214` (`UD-Q2_K_XL`)** | **13/50 (26.0%)** | 66.19 | **59.88** | **100.0%** (15/15) | 1 → 0 | 0 | 0 | 342.0 ms / 350.1 ms |
| `qwen4_35b_a3b` (`Q8_0`) | 5/50 (10.0%) | 57.17 | 49.87 | 100.0% (14/15)* | 1 → 0 | 0 | 0 | **231.3 ms / 229.3 ms** |
| `deepseek_v4_1_gsq_rco_iq1_m` (`IQ1_M`) | 8/50 (16.0%) | 54.94 | 48.52 | 100.0% (15/15) | 2 → 0 | 0 | 0 | 292.1 ms / 300.6 ms |
| `qwen3.8_27b` (BF16) | 6/50 (12.0%) | 45.82 | 40.13 | 100.0% (15/15) | 1 → 0 | 0 | 0 | 1,143.2 ms / 1,166.0 ms |

\* `qwen4_35b_a3b` inserted a comma on `neg_014` (`唔該埋單` → `唔該，埋單`).

### Simplified-Character Flag Analysis (`simp_raw`)

All five models had **zero true simplified-character leaks**. `Q8_0` achieved **`0 → 0`** raw; every earlier `simp_raw` flag was Cantonese colloquial verbal marker **`吓`** (`haa5`), which `OpenCC`/`safe_s2t` converts to `嚇` ("scare"):

- `deepseek_v4_1_flash_1214_q8_0`: none (`pos_029` wrote `試着`).
- `deepseek_v4_1_flash_1214` (`UD-Q2_K_XL`): `pos_029` (`試吓` → `試嚇`).
- `deepseek_v4_1_gsq_rco_iq1_m`: `pos_029` (`試穿吓` → `試穿嚇`), `pos_049` (`傾吓偈` → `傾嚇偈`).
- `qwen4_35b_a3b` & `qwen3.8_27b`: `pos_049` (`傾吓偈` → `傾嚇偈`).

`01_pull_and_curate_dpo.py` maps `吓` → `下` on teacher outputs prior to `safe_s2t` as a permanent safeguard.

## 3. `Q8_0` vs `UD-Q2_K_XL` Delta & Side-by-Side Comparison

Relative to `UD-Q2_K_XL`:
- **Clean CJK `chrF` (c6,w0):** **+0.44** (`66.63` vs `66.19`, highest across all 5 models)
- **Exact / Variant (`n=50`):** **−4.0 pts** (`22.0%` vs `26.0%`; 11 vs 13 hits)
- **Logged `chrF++` (w2):** **−0.19** (`59.69` vs `59.88`)
- **Neg Verbatim (`n=15`):** `15/15` vs `15/15` (tied 100%)
- **`simp_raw`:** `0` vs `1` (−1 flag)
- **Latency (`p50` / mean):** `+37.9 ms` / `+35.6 ms` (`379.9 / 385.7 ms` vs `342.0 / 350.1 ms`)
- **Footprint / Download time:** `+202.7 GB` (`514.5 GB` vs `311.8 GB`), `+30.1 min` (`81.0 min` vs `50.9 min`)

Only **13 / 65** items differed between `Q8_0` and `UD-Q2_K_XL` (52/65 identical):

| ID | Input | Reference | `UD-Q2_K_XL` (311.8 GB) | `Q8_0` (514.5 GB) | Observation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pos_002` | 不要辣，幫我打包 | 唔要辣，幫我拎走 | 唔要辣，幫我包走 | 唔要辣，幫我打包 | `Q2` slightly more colloquial (`包走` vs `打包`) |
| `pos_003` | 服務員，買單 | 唔該，埋單 | **唔該，埋單** | 服務員，埋單 | **`Q2` exact hit**; `Q8_0` kept `服務員` |
| `pos_009` | 我不吃香菜和蔥，謝謝 | 我唔食芫荽同蔥，唔該 | 我唔食芫茜同蔥，唔該晒 | **我唔食芫荽同蔥，唔該晒** | `Q8_0` used standard HK orthography (`芫荽`) |
| `pos_014` | 请给我两双筷子和一个勺子 | 唔該畀兩對筷子同一個匙羹我 | 唔該俾我兩對筷子同一個匙羹 | 唔該俾兩對筷子同一個羹我 | Both natural HK Cantonese |
| `pos_015` | 我們兩個人，要靠窗的座位 | 我哋兩個人，想坐近窗嘅位 | 我哋兩個人，要坐窗邊 | **我哋兩個人，要坐窗邊嘅位** | `Q8_0` closer to reference (`嘅位`) |
| `pos_023` | 这班车是不是去旺角的 | 呢架車係咪去旺角㗎 | 呢班車係咪去旺角㗎？ | 呢班車係咪去旺角㗎 | Punctuation only |
| `pos_027` | 下一班車還有幾分鐘才到 | 下班車仲有幾分鐘先到 | 下一班車仲有幾分鐘先到 | 下一班車仲有幾多分鐘先到 | Equivalent |
| `pos_029` | 我可以試穿一下這雙鞋子嗎 | 我可唔可以試下呢對鞋 | 我可唔可以試嚇呢對鞋呀 | 我可唔可以試着呢對鞋呀 | `Q2` used `試吓`; `Q8_0` used `試着` |
| `pos_030` | 請問可以刷信用卡或者用支付寶嗎 | 請問收唔收信用卡或者支付寶 | 請問可唔可以刷卡或者用支付寶？ | **請問可唔可以碌卡或者用支付寶呀** | **`Q8_0` authentic HK `碌卡`** |
| `pos_039` | 不好意思，我聽不懂廣東話，請說慢一點 | 唔好意思，我聽唔明廣東話，唔該講慢啲 | 唔好意思，我聽唔明廣東話，講慢啲吖 | 唔好意思，我聽唔明廣東話，請講慢啲 | Both natural (`吖` vs `請`) |
| `pos_046` | 這個東西太重了，我拿不動 | 呢件嘢太重喇，我拎唔起 | 呢樣嘢太重喇，我攞唔郁 | **呢樣嘢太重喇，我拎唔郁** | `Q8_0` matches `拎` |
| `pos_047` | 麻煩借過一下，我要出去 | 唔該借借，我要出去 | **唔該借借，我要出去** | 唔好意思，借借，我要出去 | **`Q2` exact hit**; `Q8_0` slightly more formal |
| `pos_050` | 如果沒什麼事，我就先回家了 | 如果冇乜嘢事，我就返屋企先喇 | 如果冇咩事，我就走先喇 | **如果冇咩事，我就返屋企先喇** | **`Q8_0` preserved `返屋企`** |

### Quantization Trade-Off Summary (`Q8_0` vs `UD-Q2_K_XL` vs `GSQ-RCO IQ1_M`)
- **Massive jump from `IQ1_M` → `UD-Q2_K_XL`:** +10.0 pts exact match, **+11.25 CJK `chrF`**, because 1.75-bit compression heavily loses low-resource Cantonese vocabulary.
- **Diminishing / mixed jump from `UD-Q2_K_XL` → `Q8_0`:** **+0.44 CJK `chrF`**, **`0` raw simplified flags**, stronger fidelity on some HK idioms (`碌卡`, `返屋企`, `芫荽`, `拎唔郁`), but **−4.0 pts exact match** (`服務員，埋單`, `唔好意思，借借`), +38 ms p50 latency, and +203 GB disk / +30 min download. Because `Q8_0` fits cleanly on 4×A800 with `--lazy-mode auto`, either is viable on `sctsvr1`.

## 4. Production Recommendation

- **Default configured teacher (`01_pull_and_curate_dpo.py`):** **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF:Q8_0`** with `--lazy-mode auto` (highest clean CJK `chrF = 66.63`, `0` raw simplified leaks, native `llama.cpp` support on 4×A800).
- **Efficiency-first alternative (saves 203 GB & 30 min download with ~equal quality):** **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL`** (`66.19` `chrF`, `26.0%` exact match, 342 ms p50).
- **Ultra-lightweight fallback (<10 min download, 55.9 GB):** **`unsloth/Qwen4-35B-A3B-GGUF:Q8_0`** (`57.17` `chrF`, 231 ms p50).
- **Avoid:** `ISTA-DASLab GSQ-RCO IQ1_M` (`54.94` `chrF`) for Cantonese curation.

> **Curation safeguard:** Always keep the **bidirectional Judge Margin Filter** enabled (default in `01_pull_and_curate_dpo.py`) and skip gold rule/cache hits (`stage in {"colloquialCache", "override"}`) — even `Q8_0` occasionally regresses to Mandarin phrasing like `服務員，埋單`, `打包`, or `航站樓`!
