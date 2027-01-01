# Full-Stack 16 GB Blackwell LLM Inference (v5.2): 57/57 Fused Tensor Core `mmq-few`, Lossless IQ/K-Quant Fusion, Multi-Shape CUDA Graphs, Quantized MMA FlashAttention, and Tile-Aligned Cascade Speculation

**Author:** Batuhan Erenler  
**Date:** January 2027  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, Blackwell, 70 SMs, 48 MB L2, 896 GB/s nominal GDDR7)  
**Target Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (27.85B params, 9.924 GB GPU weights, 13 mixed quant formats, 39 SWA + 13 Global layers, 16:1 GQA) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers, 2048 SWA KV)  
**Base Commit:** `ggml-org/llama.cpp` @ `9835ebd` (CUDA Toolkit 13.0.88, Driver 610.88 / CUDA 13.3 runtime)  
**Repository:** https://github.com/batuhanerenler/blackwell-iq-fused-gemv  

---

## Abstract

Running frontier 30B-class reasoning and coding models locally on a consumer 16 GB GPU across 128K–256K context windows hits four successive walls: (1) heterogeneous 1.5–4-bit GSQ-RCO weight dequantization & mixed-precision fusion (v1–v2: **70.83 ± 0.36 tok/s** single-token decode = **95.2%** of the measured **807.9 GB/s** GDDR7 ceiling, empirical Shannon entropy proof of **97.25%–99.78%**, and `0.00000` PPL parity across `b = 1..256`), (2) the 74.4 tok/s DRAM bandwidth wall (v3: **DFlash-2** dynamic drafting with `--spec-draft-p-min 0.50`), (3) long-context KV cache bandwidth & precision degradation (v4: **Native In-Tile Dequant Tensor Core MMA FlashAttention** reclaiming **~800 MiB** scratch VRAM with `+0.00000` 16K PPL parity + **Hybrid SWA-F16 KV** reaching lossless F16 16K PPL `1.1986` and fitting **128K–256K `-np 2` + DFlash-2** in 16 GB), and (4) **runtime launch thrashing and speculative verification throughput (`b = 5..48`)**.

In **v5.0–v5.1**, profiling live speculative generation under a strict **zero-quality-loss** constraint yields four architectural upgrades:
1. **Multi-Shape CUDA Graph Cache (`ggml-cuda.cu`, `common-context.cuh`):** Replaces upstream's single `nodes[0]` key (**89% cache miss rate** under dynamic DFlash-2) with an O(1) structural shape hash (32-slot LRU), delivering **+5.8% to +7.5%** isolated live speedup with **100% character-identical output**.
2. **100% Blackwell `sm_120a` INT8 Tensor Core `mmq-few` Coverage across `b = 5..32` (`mmq-few.cu`):** v5.0 added `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, and `IQ2_XXS` (+11.7% to +26.1% over v4.0), covering 88.3% of GPU weights. **v5.1** closes the final **11.7% gap (55 tensors / 1,159.3 MB)** by adding `Q2_K`, `Q2_0`, algebraic-folded `IQ1_S`/`IQ1_M` (`w = (8·grid - (7 or 9))/8`, single MMA, zero `DS4`, zero float delta), lowering `IQ4_XS` `min_ncols` `6 → 5` (covering the `714.4 MB` `output.weight`), and extending `MMQ_FEW_MAX_NCG` from `3 → 4` (`b = 25..32`). Interleaved `v5.0 → v5.1` verification speeds up by an additional **+3.5% to +20.3%** across `pp5..pp32` (`pp12: +20.3%`, `pp16: +17.3%` at `686.2 tok/s`, `pp24: +16.4%` at `911.3 tok/s`, `pp28: +19.0%` at `859.6 tok/s`, `pp32: +16.2%` at `960.4 tok/s`, breaking **1,010.1 tok/s** peak!).
3. **Lossless Cascade Speculation (`ngram-mod,draft-dflash2`):** Zero-VRAM CPU `ngram-mod` (`n_max=48`) ahead of GPU DFlash-2 (`n_max=15, p_min=0.50`) lifts interleaved cold live speeds in v5.1 to **269.58 tok/s** unseen fresh Python (**+9.41%** over v5.0, **100% char-identical**), **71.94 tok/s** unseen Turkish (**+5.12%**), **726.68 tok/s** realistic code editing (**100% char-identical**, `468/468`), and **10/10 exact recall** on 60,289-token 5-needle NIAH.
4. **Long-Context Numerical Safety (v5.1):** Backported upstream `#36325` (`fattn_limit_KQ_sum` FP16 `VKQ` overflow guard, **0.00%** 60K prefill overhead: `1682 vs 1682 tok/s`) and `#36012` (RoPE K-shift magnitude fix).

Strict 16K context perplexity parity (32,768 tokens) confirms **`0.0000`** drift at `b=32` (`1.0832 == 1.0832`, **-8.6%** wall time) and `b=256` (`1.0830 == 1.0830`), and sharper `c=512` PPL at `b=16` (`7.4472 → 7.4411`). We catalog **17 empirically rejected optimizations** across v1–v5.1.

---

## 1. Hardware Roofline, Shannon Entropy, & Weight/KV Foundations (v1–v4)

- **GDDR7 ceiling (`bench_stream.cu`):** **807.9 GB/s** sustained read-only bandwidth → **~74.4 tok/s** single-token ceiling for 9.924 GB GPU weights.
- **Shannon entropy bound (`measure_entropy.py`):** **97.25%–99.78%** density across all 8 GSQ-RCO weight formats, mathematically ruling out lossless weight compression.
- **v1–v2 Lossless `sm_120a` GEMV/MMVQ:** Idle `tg128` `61.80 → 70.83 ± 0.36 tok/s` (95.2% of ceiling); exact `0.00000` PPL parity across `b = 1..256`.
- **v4.0 Native Quantized MMA FlashAttention + Hybrid SWA-F16 KV (`LLAMA_KV_SWA_F16=1`):** Reclaims ~800 MiB temporary F16 scratch VRAM, boosts 64K decode `+9.6% to +24.4%` and 112K decode `+19.1%` (`49.11 → 58.47 tok/s`), achieves lossless F16-level 16K PPL (`1.1986` on `q8_0/q8_0`), and fits **128K (`q8_0/q8_0`), 192K (`q8_0/q4_0`), and 256K (`q4_0/q4_0`) `-np 2` + DFlash-2** 100% GPU-resident in 16 GB VRAM.

---

## 2. [v5.0 → v5.1] 100% Tensor Core `mmq-few` (`b=5..32`), Multi-Shape Graphs, & Cascade Speculation

### 2.1 Multi-Shape CUDA Graph Cache (v5.0)
- **Diagnosis:** With `GGML_CUDA_GRAPH_DEBUG=1` on live DFlash-2 (`p_min=0.50`), `llama-server` achieved only `6/53` graph reuses (`11%`) on target and `0%` on `ctx_dft`.
- **Solution:** O(1) `uint64_t` structural shape hash (`nodes[0] + n_nodes + sampled op/type/ne[0..3]`, 32-slot LRU via `GGML_CUDA_GRAPH_CACHE_SIZE`).
- **Isolated A/B (`cache=1` vs `cache=32`):** Fresh Python `+7.45%` (`123.2 → 132.4`), Code Edit `+5.82%` (`221.9 → 234.8`), 24K Context `+5.76%` (`99.7 → 105.5`), all 100% char-identical.

### 2.2 100% Blackwell INT8 Tensor Core `mmq-few` (`b=5..32`) (v5.0 + v5.1)
- **v5.0 (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, zero-carry `IQ3_S`):** +11.7% to +26.1% over v4.0 (`pp8: 275.5 → 347.4`, `pp16: 504.3 → 616.8`), covering 88.3% of GPU weights.
- **v5.1 Closing the Final 11.7% (55 tensors / 1,159.3 MB) + `MMQ_FEW_MAX_NCG = 4`:**
  - **`IQ1_S` & `IQ1_M` Algebraic Exact Integer Folding:** Because `IQ1S_DELTA == IQ1M_DELTA == 0.125`, `w = (grid - 1) ± 0.125 = (8·grid - (7 or 9)) / 8 ∈ {-9, -7, -1, +1, +7, +9}` via `__vsub4(v << 3, neg ? 0x09090909 : 0x07070707)` with scale `d * 0.125f` → **single INT8 MMA, zero `DS4`, zero `sumy`, zero float delta**.
  - **`Q2_K` (23 tensors, 691.1 MB) & `Q2_0` (8 tensors, 180.2 MB):** Exact `k16` sub-block `sc`/`m` via `mmq_few_mma_k16` (`Q2_K`) and 4-`PRMT` unpack (`Q2_0`) in FP32 `D4` layout.
  - **`IQ4_XS` `min_ncols = 5`:** Brings the `714.4 MB` `output.weight` into `mmq-few` at `b = 5`.
  - **`MMQ_FEW_MAX_NCG = 4` (`b = 25..32`):** Extends `mmq-few` to 4 column groups (`pp28: 722.4 → 859.6, +18.99%`; `pp32: 826.5 → 960.4, +16.20%`, peak **`1,010.1 tok/s`**!).
- **Interleaved `v5.0 → v5.1` `llama-bench` Gains (2-Round Avg):** `pp5 +3.49%`, `pp6 +6.42%`, `pp8 +10.38%`, `pp10 +18.44%`, `pp12 +20.34%`, `pp15 +18.06%`, `pp16 +17.32%` (`584.9 → 686.2`), `pp20 +16.41%`, `pp24 +16.43%` (`782.7 → 911.3`), `pp28 +18.99%` (`722.4 → 859.6`), `pp32 +16.20%` (`826.5 → 960.4`).

### 2.3 Long-Context Safety Fixes & Strict Zero-Loss Verification (v5.1)
- **Upstream `#36325` (`fattn_limit_KQ_sum`) & `#36012` (RoPE K-shift):** Protects 128K–256K sessions from FP16 `VKQ` accumulator overflow and KV-shift drift at **0.00%** prefill overhead (`1682 vs 1682 tok/s` at 60K).
- **Perplexity Parity (`q8_0/q8_0 + SWA-F16`):**
  - `c=512 × 4`: `b=16: 7.4472 → 7.4411` (`-0.0061`, sharper), `b=24: 7.4525 → 7.4505`, `b=32: 7.4501 → 7.4497`.
  - `c=16K × 2` (32,768 tokens): `b=16: 1.0828 → 1.0830` (`-13.1%` wall time), `b=32: 1.0832 == 1.0832` (`0.0000` delta, `-8.6%` wall time), `b=256: 1.0830 == 1.0830` (`0.0000` delta).
- **Production Launchers (RTX 5070 Ti 16 GB):** 128K `-np 2` (`15,016 MiB`, `268.51 tok/s`) & 256K `-np 2` (`15,104 MiB`, `282.66 tok/s`), both `6.1s` cold boot.

## 2.4 [v5.2] 57/57 Fused `gate+up+SwiGLU` `mmq-few`, Tile-Aligned `ngram63`, & Yield-Worker Fix
- **57/57 Inlined Interleaved Fused `mmq-few` (`ncg=2`, `b=9..16`):** 37 canonical pairs cover 52/52 Muse-Glimmer mixed/same-type `D4` FFN + 5/5 DFlash-2 `Q4_K` (`DS4`) FFN + all 17 same-type integer formats. Identical register/SMEM budget to unfused `nmt=2`; `0.000000` PPL diff (`c=512 ub=16: 7.444500`, `c=16K 32,768 tok: 1.083100`); isolated `pp16` **+7.24%** (`663.94 → 711.98`, peak **`758.4 tok/s`**), live ABCCBA `FRESH_PY` **+4.38%**, `NIAH_60K` **+2.92%**.
- **Tile-Aligned `--spec-ngram-mod-n-max 63` & Upstream `#36248` Yield-Worker Fix:** Bypasses the `b=49` MMQ tile cliff (`-13.8%` vs `b=48`) to hit `b=64` (`+28.9%` over `b=49`) and removes 3 idle worker-thread wake stalls per speculative round. Interleaved 2-round ABBA live gains (`v5.1 → v5.2`): `CODE_EDIT` **+12.38%** (`699.81 → 786.48`, cold peak **`877.21`**), `NIAH_60K` **+7.47%** (`186.74 → 200.68`, cold peak **`229.50`**, **10/10 recall**), `FRESH_PY` cold peak **`291.11 tok/s`**, **4/4 `eq=True` char-identical**.

---

## 3. Twenty-One Empirically Rejected Optimizations (v1–v5.2)

- **#18–#21 (v5.2):** `--backend-sampling` (`-6.80%` 60K NIAH), scalar fused `dflash2_conv` (`-8.51%` `FRESH_PY` vs vectorized+PDL CUDA Graph micro-kernels), `min_ncols=4` (`-6.58%` `FRESH_TR` + `eq=False`), and `p_min=0.45/0.55` (`-6%..-12%`, confirming `0.50` optimum).

Includes v1–v5.0 ablations #1–#15 plus two new **v5.1** ablations cleanly reverted after interleaved isolation:
- **#16 [v5.1] Per-graph `mmq-few` `src1` `Q8_1` activation cache (`mmq_few_q8_cache`):** Bit-exact (`exact_txt=True`, `exact_acc=True`), but inside captured Blackwell CUDA graphs `quantize_mmq_few_q8_1_cuda` takes only ~3 µs/call, yielding `~+0.1%` net delta (`FRESH_PY -0.36%`, `FRESH_TR +0.63%`, `CODE_EDIT +0.54%`, `NIAH_60K -0.46%`) — below WDDM noise while adding 2 MiB persistent VRAM and invalidation complexity. Reverted.
- **#17 [v5.1] DFlash-2 anchor logit skip (`batch.add(..., i > 0)` in `common/speculative.cpp`):** Since `ceil(15/8) == ceil(16/8) == 2`, skipping token `0` saves zero `mmq-few` column groups on `output.weight` while triggering `sorted_output=false` and an extra `GGML_OP_GET_ROWS` gather. Reverted.
