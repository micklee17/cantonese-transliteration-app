# Scientific On-Policy DPO Validation Report (`v2.2.0` → DPO Candidates)

**Date:** 2026-12-25  
**Base Model:** `micklee17/t5gemma-2-270m-hk-cantonese` (`v2.2.0`, BF16 pruned 18,048-token checkpoint)  
**Teacher & Blind Judge:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF:Q8_0` (`llama.cpp` CUDA `sm_80`, `--lazy-mode auto`, 287.8 GiB VRAM + 194.6 GiB lazy Engram)  
**On-Policy Telemetry Batch:** 200 unique unseen queries (180 Mandarin + 20 HK negatives, zero overlap with `eval_mini.jsonl` or `colloquial_cache.json`), inferred on-policy with deployed INT4 ONNX `v2.2.0`, pace-injected into Cloudflare Worker/D1 (`session_hash="dpo_eval_batch"`), and pulled back via `/api/export`.  
**Raw Experiment JSON:** [`dpo_validation_experiment.json`](./dpo_validation_experiment.json)

---

## 1. Stage 1: Curation & Bidirectional Judge Margin Filter

Every candidate passed through deterministic hard checks (`same`, `len`, `simp`, `g2p`, `polarity`) followed by **bidirectional position-debiased blind pairwise judging** (`A=rejected, B=chosen` AND `A=chosen, B=rejected`) reusing `DeepSeek Q8_0`:

| Category | Count | Share of 200 | Share of 157 diffs | Disposition |
| :--- | ---: | ---: | ---: | :--- |
| Identical to `v2.2.0` (`same`) | 43 | 21.5% | — | Dropped |
| Hard rule failures (`simp` / `g2p` / `polarity` / `len`) | **0** | 0.0% | — | Dropped |
| **`margin_tie`** (equivalent paraphrase / tie / order-inconsistent) | **104** | **52.0%** | **66.2%** | Excluded from filtered set |
| **`teacher_worse`** (`v2.2.0` beat `Q8_0` in both orders) | **7** | **3.5%** | **4.5%** | Excluded from filtered set |
| **`strict_win`** (`Q8_0` beat `v2.2.0` in both orders) | **46** | **23.0%** | **29.3%** | Kept (`38 train` + `8 holdout`) |

- **Unfiltered ablation training set (`dpo_train_unfiltered.jsonl`):** **132 pairs** (same `src_s2t` SHA-256 `bucket >= 20` split → zero overlap with the 8-item `dpo_holdout.jsonl`).
- **Filtered training set (`dpo_train.jsonl`):** **38 pairs** (small sample — explicitly noted below).

### Audit Samples Caught by Judge Margin Filter

**A. `strict_win` (Kept — genuine `v2.2.0` bugs fixed by `Q8_0`):**

| Input | `v2.2.0` (`rejected`) | `Q8_0` (`chosen`) | Votes (`AB`/`BA`) |
| :--- | :--- | :--- | :---: |
| 請問這個巴士站還有最後一班車嗎 | 請問呢個巴士站仲有得尾班車？ | 請問呢個巴士站仲有冇尾班車呀 | `B`/`A` |
| 不要急，慢慢來，時間還來得及 | 唔使急，慢慢嚟，時間仲嚟得緊 | 唔使急，慢慢嚟，時間仲趕得切 | `B`/`A` |
| 電梯壞了嗎，有扶手電梯嗎 | 升降機壞咗未，有扶手升降 | 部𨋢壞咗呀？有冇扶手電梯呀？ | `B`/`A` |
| 有沒有更透氣的純棉襪子 | 有冇透氣啲嘅粉棉襪？ | 有冇透氣啲嘅純棉襪？ | `B`/`A` |
| 有沒有不犯困的止咳糖漿 | 有冇唔傷眼嘅止咳糖漿 | 有冇唔會眼瞓嘅止咳糖漿 | `B`/`A` |
| 請問停車場收費怎麼計算 | 請問停車場幾錢使唔使計 | 請問停車場收費點計？ | `B`/`A` |
| 我坐過站了，要怎麼坐回去 | 我坐過閘喇，要點樣坐返去 | 我坐過咗站，要點樣坐返轉頭 | `B`/`A` |
| 幫我把牛排煎到七成熟 | 唔該幫我煎到牛扒 | 幫我將塊牛扒煎到七成熟 | `B`/`A` |

**B. `margin_tie` (Filtered out — equivalent paraphrases; would have punished good `v2.2.0` phrasing):**

| Input | `v2.2.0` | `Q8_0` | Votes (`AB`/`BA`) |
| :--- | :--- | :--- | :---: |
| 老闆，給我來一份叉燒雙拼飯 | 老細，畀份叉燒雙拼飯我啦 | 老闆，畀我嚟一份叉燒雙拼飯 | `A`/`A` |
| 請問這裡有沒有兒童座椅 | 請問呢度有冇BB椅？ | 請問呢度有冇兒童座椅 | `A`/`A` |
| 我們可以打包剩下的菜嗎 | 我哋可唔可以拎走剩低嘅餸？ | 我哋可唔可以打包啲剩餸呀 | `A`/`A` |
| 不好意思，你上錯菜了，我點的不是這個 | 唔好意思，你上錯餸，我叫嘅唔係呢個 | 唔好意思，你上錯菜喇，我點嘅唔係呢個 | `A`/`A` |
| 我想去銀行兌換一些港幣零錢 | 我想去銀行換啲港幣散銀 | 我想去銀行兌換啲港幣零錢 | `A`/`A` |

**C. `teacher_worse` (Filtered out — `v2.2.0` beat `Q8_0` in both orders!):**

| Input | `v2.2.0` (Better) | `Q8_0` (Worse) | Votes (`AB`/`BA`) |
| :--- | :--- | :--- | :---: |
| 請問去海洋公園要坐幾號線 | 請問去海洋公園要搭幾號線 | 請問去海洋公園要坐幾號線 | `A`/`B` |
| 登機口在哪個航站樓 | 登機閘喺邊個客運大樓 | 登機口喺邊個航站樓 | `A`/`B` |
| 請問這件外套可以試穿嗎 | 唔該，呢件外套可唔可以試身？ | 請問呢件外套可唔可以試穿呀 | `A`/`B` |
| 這個充電寶可以帶上飛機嗎 | 呢個尿袋可唔可以帶上飛機？ | 呢個尿袋可以帶上飛機嗎 | `A`/`B` |
| 麻煩給我拿一瓶未開封的新貨 | 唔該幫我拎支未開封嘅新貨 | 唔該幫我攞一瓶未開封嘅新貨 | `A`/`B` |
| 請問這裡的插座電壓是多少伏 | 請問呢度嘅插蘇電壓係幾多伏 | 請問呢度嘅插座電壓係幾多伏 | `A`/`B` |

> **Finding #1:** Running bidirectional Judge Margin Filtering proved **essential for data quality** — **70.7% (111 / 157)** of teacher-vs-student differences were either equivalent paraphrases or cases where `v2.2.0` was actually **more idiomatic Hong Kong Cantonese** (`搭`, `客運大樓`, `試身`, `插蘇`, `支`, `拎走`, `老細`, `散銀`).

---

## 2. Stage 2: Training Curves (A800 GPU)

| Run | Data (`n`) | Epochs / LR / `nll_alpha` | Opt Steps | Time | `dpo_loss` (start → end) | `margin` (start → end) | `param_norm` |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| `dpo_e2_lr5e6` | Filtered (`38`) | 2 ep, `5e-6`, `0.10` | 5 | 13.6 s | `0.6931 → 0.6720` | `0.0000 → 0.0431` | `241.2077 → 241.2077` |
| `dpo_e3_lr3e6` | Filtered (`38`) | 3 ep, `3e-6`, `0.15` | 8 | 19.4 s | `0.6931 → 0.6803` | `0.0000 → 0.0260` | `241.2077 → 241.2077` |
| `dpo_unfiltered_e2_lr5e6` | Unfiltered (`132`) | 2 ep, `5e-6`, `0.10` | 17 | 42.4 s | `0.6931 → 0.6771` | `0.0000 → 0.0325` | `241.2077 → 241.2077` |

All three runs stayed **very close to `v2.2.0`** (`batch=4, grad_accum=4` → effective batch 16 yielded only 5–17 optimizer steps; final DPO reward margin remained small at `0.026–0.043`).

---

## 3. Stage 3 & Stage 4: BEFORE vs AFTER Evaluation & Ablation

### Quantitative Metrics

| Model | Data (`n`) | `eval_mini` Exact (`n=50`) | `eval_mini` `chrF` (c6,w0) | `eval_mini` Neg (`n=15`) | `dpo_holdout` Exact (`n=8`) | `dpo_holdout` `chrF` (c6,w0) | Simp / G2P / Pol | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`baseline_v2_2`** | — | **16.0%** | 63.62 | **100.0%** | 25.0% | 75.26 | `0 / 0 / 0` | PASS |
| `dpo_e2_lr5e6` | Filtered (`38`) | **16.0%** | 63.88 (+0.26) | **100.0%** | 25.0% | 71.83 (−3.43) | `0 / 0 / 0` | PASS |
| **`dpo_e3_lr3e6`** (selected filtered) | Filtered (`38`) | **16.0%** | 63.88 (+0.26) | **100.0%** | 25.0% | 75.26 (±0.00) | `0 / 0 / 0` | PASS |
| `dpo_unfiltered_e2_lr5e6` (ablation) | Unfiltered (`132`) | **12.0% (−4.0)** | **64.73 (+1.11)** | **100.0%** | 25.0% | **75.62 (+0.36)** | `0 / 0 / 0` | PASS |

### Position-Debiased Blind A/B Judge (`DeepSeek Q8_0`, AB & BA Orders)

| Comparison | Split | Changed Items | `dpo_win` | `base_win` | `tie` | Note |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `dpo_e3_lr3e6` vs `baseline_v2_2` | `eval_mini` (65) | 2 | 0 | 0 | 2 | Both `AB=A, BA=A` (position bias on near-identical outputs) |
| `dpo_e3_lr3e6` vs `baseline_v2_2` | `dpo_holdout` (8) | 0 | 0 | 0 | 0 | Identical predictions |
| `dpo_unfiltered_e2_lr5e6` vs `baseline_v2_2` | `eval_mini` (65) | 8 | 0 | 0 | 8 | All 8 `AB=A, BA=A` (position bias on subtle wording changes) |
| `dpo_unfiltered_e2_lr5e6` vs `baseline_v2_2` | `dpo_holdout` (8) | 1 | 0 | 0 | 1 | `AB=A, BA=A` |

> **Judge reliability note:** Every single pairwise call on closely matched DPO vs baseline outputs returned `A` regardless of swap (`ab="A", ba="A"`). Our bidirectional position-debiased rule (`B` in AB AND `A` in BA required for a strict win) successfully prevented option-A bias from manufacturing spurious wins or losses.

---

## 4. Concrete Output Changes (Improved & Regressed)

### Filtered Winner (`dpo_e3_lr3e6`, 2/65 changed on `eval_mini`, 0/8 on `dpo_holdout`)

| Input | `baseline_v2_2` | `dpo_e3_lr3e6` | Assessment |
| :--- | :--- | :--- | :--- |
| 我可以試穿一下這雙鞋子嗎 | 我可唔可以試着對鞋？ | 我可唔可以試着下呢對鞋？ | Slight improvement (`呢對鞋` + `下` more natural) |
| 不好意思，我聽不懂廣東話，請說慢一點 | 唔好意思，我聽唔明廣東話，可唔可以講慢啲呀？ | 唔好意思，我聽唔明廣東話，可唔可以講慢啲？ | Minor particle drop (`呀`) |

### Unfiltered Ablation (`dpo_unfiltered_e2_lr5e6`, 8/65 changed on `eval_mini`, 1/8 on `dpo_holdout`)

| Input | `baseline_v2_2` | `dpo_unfiltered_e2_lr5e6` | Assessment |
| :--- | :--- | :--- | :--- |
| 如果沒什麼事，我就先回家了 | 如果冇乜事，我就先返屋企喇 | 如果冇乜嘢，我就先返屋企喇 | Neutral / slight awkwardness (`冇乜嘢`) |
| 我可以試穿一下這雙鞋子嗎 | 我可唔可以試着對鞋？ | 我可唔可以試着下呢對鞋？ | Slight improvement |
| 請問地鐵站在哪裡 | 請問地鐵站喺邊度呀？ | 請問地鐵站喺邊度 | Particle dropped (`呀`) |
| **我要在這個站轉乘荃灣線** | **我要喺呢個站轉荃灣線** | **我要喺呢個站轉乘荃灣線** | **Regression** (`轉` → written `轉乘`) |
| **别生气了，大家随便聊聊天** | **唔好嬲啦，大家傾下偈啦。** | **唔好嬲啦，大家隨便傾下偈啦** | **Regression** (added written `隨便`) |
| **現在幾點了** | **而家幾點喇** | **而家幾點** | **Regression** (dropped natural `喇`) |
| **非常感謝你的幫忙** | **多謝你幫手呀** | **多謝你幫手** | Neutral / particle dropped |
| 這個款式是今年新款還是去年的 (`holdout`) | 呢個款係今年新款定係去年嗰啲 | 呢個款係今年新款定係去年 | Mixed (removed awkward `嗰啲` but dropped nominalizer `嘅`) |

---

## 5. Honest Verdict & Next Steps

1. **Does the pipeline work end-to-end safely?** **Yes.** Zero simplified leaks, 100% G2P, 0 polarity flips, 100% negative preservation across all 4 models, and the bidirectional Judge Margin Filter cleanly removed 104 equivalent paraphrases + 7 worse-teacher pairs while keeping genuine bug fixes (`仲有得尾班車？`, `仲嚟得緊`, `部𨋢`, `唔傷眼`, `粉棉襪`).
2. **Did this single 200-query batch produce a release-worthy `v2.3.0` improvement?** **No — do NOT publish `v2.3.0` yet.**
   - Filtered `dpo_e3_lr3e6` (`n=38`, 8 optimizer steps, `margin=0.026`) barely moved the model (`+0.26` `eval_mini` `chrF`, `0` holdout changes, `0 win / 0 loss / 2 tie`).
   - Unfiltered `dpo_unfiltered_e2_lr5e6` (`n=132`, 17 optimizer steps) pushed `chrF` slightly up (`+1.11`), **but caused `eval_mini` exact match to drop −4.0 pts (`16% → 12%`) and introduced subtle written-register regressions (`轉乘`, `隨便`, dropping `喇`/`呀`)**, directly validating why un-filtered teacher paraphrases hurt idiomatic Cantonese!
3. **Why wasn't the gain larger, and how to make DPO truly move the needle next round:**
   - **Data scale:** 200 queries yielded only **38 `strict_win` training pairs** because `v2.2.0` is already strong on routine sentences (`same=43`, `margin_tie=104`, `teacher_worse=7`). We need **≥ 1,500–3,000 real user queries** (or targeted hard-case mining) to collect **≥ 300–500 `strict_win` pairs**!
   - **Optimization strength:** With `effective_batch=16`, 38 pairs = 5–8 optimizer steps (`margin ≤ 0.04`). With ≥ 300 `strict_win` pairs (plus smaller `grad_accum=2` or tuned `lr=1e-5` / `beta=0.1`), DPO will actually separate `chosen` vs `rejected` margins meaningfully without regressing on clean Cantonese.
   - **Decision:** Keep **`micklee17/t5gemma-2-270m-hk-cantonese` (`v2.2.0`)** untouched on Hugging Face for now until a larger filtered `strict_win` batch yields a clear blind-judge win rate and `eval_mini` exact/chrF gain.
