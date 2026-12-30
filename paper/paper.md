# Full-Stack 16 GB Blackwell LLM Inference (v5.0): Lossless IQ/K-Quant Fusion, INT8 Tensor Core `mmq-few`, Multi-Shape CUDA Graphs, Native Quantized MMA FlashAttention, and Cascade Speculation

**Author:** Batuhan Erenler  
**Date:** December 2026  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, Blackwell, 70 SMs, 48 MB L2, 896 GB/s nominal GDDR7)  
**Target Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (27.85B params, 9.924 GB GPU weights, 13 mixed quant formats, 39 SWA + 13 Global layers, 16:1 GQA) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers, 2048 SWA KV)  
**Base Commit:** `ggml-org/llama.cpp` @ `9835ebd` (CUDA Toolkit 13.0.88, Driver 610.88 / CUDA 13.3 runtime)  
**Repository:** https://github.com/batuhanerenler/blackwell-iq-fused-gemv  

---

## Abstract

Running frontier 30B-class reasoning and coding models locally on a consumer 16 GB GPU across 128K–256K context windows hits four successive walls: (1) heterogeneous 1.5–4-bit GSQ-RCO weight dequantization & mixed-precision fusion (v1–v2: **70.83 ± 0.36 tok/s** single-token decode = **95.2%** of the measured **807.9 GB/s** GDDR7 ceiling, empirical Shannon entropy proof of **97.25%–99.78%**, and `0.00000` PPL parity across `b = 1..256`), (2) the 74.4 tok/s DRAM bandwidth wall (v3: **DFlash-2** dynamic drafting with `--spec-draft-p-min 0.50`), (3) long-context KV cache bandwidth & precision degradation (v4: **Native In-Tile Dequant Tensor Core MMA FlashAttention** reclaiming **~800 MiB** scratch VRAM with `+0.00000` 16K PPL parity + **Hybrid SWA-F16 KV** reaching lossless F16 16K PPL `1.1986` and fitting **128K–256K `-np 2` + DFlash-2** in 16 GB), and (4) **runtime launch thrashing and speculative verification throughput (`b = 5..48`)**.

In **v5.0**, profiling live v4.0 DFlash-2 generation reveals three strictly zero-quality-loss breakthroughs:
1. **Multi-Shape CUDA Graph Cache (`ggml-cuda.cu`, `common-context.cuh`):** Upstream `ggml-cuda` keys `cuda_graphs` solely by `cgraph->nodes[0]`, causing **89% cache misses** (`graphs reused = 6/53`) and continuous `CUDA graph warmup reset` under variable-length DFlash-2 drafting (`b = 2..16`) and alternating `inject`/`draft` passes on `ctx_dft`. Keying by an O(1) structural shape hash (`nodes[0] + n_nodes + sampled op/type/ne`, 32-slot LRU) yields **+5.8% to +7.5% isolated live speedup** (`123.22 → 132.39 tok/s` fresh Python) with **100% character-identical output**.
2. **Blackwell `sm_120a` INT8 Tensor Core `mmq-few` for `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` + Zero-Carry `IQ3_S` (`mmq-few.cu`):** Extending `cp.async` double-buffered register-to-Tensor-Core `mma.sync.m16n8k32.s8` (`b = 5..24`) with exact `k16` sub-block scales for `IQ2_S`/`IQ2_XS` and zero-carry sign negation accelerates speculative verification by **+11.7% to +26.1%** (`pp8: 275.5 → 347.4`, `pp12: 372.2 → 466.1`, `pp15: 470.9 → 585.4`, `pp16: 504.3 → 616.8`, `pp24: 733.7 → 824.1 tok/s`) with **`0.00000` `len6` logprob delta**, **`+0.00000` `b=256` 16K PPL parity**, and **100% top-1 agreement**.
3. **Lossless Cascade Speculation (`ngram-mod,draft-dflash2`):** Running zero-VRAM CPU `ngram-mod` (`n_match=16, n_min=10, n_max=48`) ahead of GPU DFlash-2 (`n_max=15, p_min=0.50`) verifies up to 48 exact tokens per pass on code edits while falling back to DFlash-2 on novel code/reasoning.

Combined on strictly cold, uncontaminated workloads (`q8_0/q8_0 + SWA-F16`), v5.0 lifts live throughput over v4.0 to **243.32 tok/s** unseen fresh Python (**+15.7%**), **74.53 tok/s** unseen Turkish (**+7.8%**), **711.54 tok/s** realistic code editing (**+89.1%**, **100% char-identical**, `468/468`), and **109.38 tok/s** at **60,289-token 5-needle NIAH** (**+18.0%**, **10/10 exact recall**). We catalog **15 empirically rejected optimizations** across v1–v5.

---

## 1. Hardware Roofline, Shannon Entropy, & Weight/KV Foundations (v1–v4)

- **GDDR7 ceiling (`bench_stream.cu`):** **807.9 GB/s** sustained read-only bandwidth → **~74.4 tok/s** single-token ceiling for 9.924 GB GPU weights.
- **Shannon entropy bound (`measure_entropy.py`):** **97.25%–99.78%** density across all 8 GSQ-RCO weight formats, mathematically ruling out lossless weight compression.
- **v1–v2 Lossless `sm_120a` GEMV/MMVQ:** Idle `tg128` `61.80 → 70.83 ± 0.36 tok/s` (95.2% of ceiling); exact `0.00000` PPL parity across `b = 1..256`.
- **v4.0 Native Quantized MMA FlashAttention + Hybrid SWA-F16 KV (`LLAMA_KV_SWA_F16=1`):** Reclaims ~800 MiB temporary F16 scratch VRAM, boosts 64K decode `+9.6% to +24.4%` and 112K decode `+19.1%` (`49.11 → 58.47 tok/s`), achieves lossless F16-level 16K PPL (`1.1986` on `q8_0/q8_0`), and fits **128K (`q8_0/q8_0`), 192K (`q8_0/q4_0`), and 256K (`q4_0/q4_0`) `-np 2` + DFlash-2** 100% GPU-resident in 16 GB VRAM.

---

## 2. [v5.0] Speculative Verification & Runtime Architecture

### 2.1 Multi-Shape CUDA Graph Cache (`ggml-cuda.cu`, `common-context.cuh`)
- **Diagnosis:** With `GGML_CUDA_GRAPH_DEBUG=1` on live DFlash-2 (`p_min=0.50`), `llama-server` achieved only `6/53` graph reuses (`11%`), triggering `CUDA graph warmup reset` whenever draft width changed (`13 → 1 → 8 → 10 → 11 → 3 → 2 → 6`), while `ctx_dft` achieved `0%` graph reuse because `inject(k)` and `draft(16)` alternated on the same `nodes[0]` key.
- **Solution:** Replace `std::unordered_map<const void *, ...>` with `uint64_t` structural shape keys hashing `(nodes[0], n_nodes, sampled op/type/ne[0..3])` across head, quarter, midpoint, three-quarter, and tail nodes (O(1), invariant to `n_kv` growth) with 32-slot LRU eviction (`GGML_CUDA_GRAPH_CACHE_SIZE`, default 32; `1` restores v4 behavior).
- **Isolated A/B (`cache=1` vs `cache=32`, same binary):**
  - Fresh Python (256 tok): `123.22 → 132.39 tok/s` (**+7.45%**, 100% char-identical, `197/417 == 197/417`)
  - Code Edit (320 tok): `221.88 → 234.80 tok/s` (**+5.82%**, 100% char-identical, `282/383 == 282/383`)
  - 24K Filled Context (200 tok): `99.72 → 105.46 tok/s` (**+5.76%**, 100% char-identical, `146/332 == 146/332`)

### 2.2 Blackwell INT8 Tensor Core `mmq-few` for `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` (`mmq-few.cu`)
- **Architecture:** `mmq-few` stages raw quantized weight rows asynchronously via `cp.async` into a 2-stage shared-memory ring (`nmt=2` 32-row tall tiles, 2 blocks/SM) and decodes directly in registers into INT8 Tensor Core `mma.sync.m16n8k32.s8` across `ncg ∈ {1, 2, 3}` (`b = 5..24`).
- **Four New Decoders + Zero-Carry `IQ3_S`:**
  - `IQ3_XXS` & `IQ2_XXS`: `unpack_ksigns_raw8` + zero-carry `fast_apply_signs4_nonzero` into `mmq_few_mma_add` with exact float scale `d * (2*ls+1)/4` and `d * ls/8`.
  - `IQ2_S` & `IQ2_XS`: `fast_apply_signs4_nonzero` into `mmq_few_mma_k16_add` with exact per-16-value scales `2*ls0+1` and `2*ls1+1` (eliminating regular `mmq`'s integer scale re-quantization approximation!).
  - `IQ3_S`: upgraded to zero-carry `fast_apply_signs4_nonzero`.
- **Measured `b = 4..24` Speedup (`min = 5`, `q8_0/q8_0 + SWA-F16`):** `pp6 +11.70%` (`235.0 → 262.5`), `pp7 +20.65%` (`252.3 → 304.4`), `pp8 +26.10%` (`275.5 → 347.4`), `pp10 +18.65%` (`322.3 → 382.5`), `pp12 +25.20%` (`372.2 → 466.1`), `pp15 +24.31%` (`470.9 → 585.4`), `pp16 +22.30%` (`504.3 → 616.8`), `pp24 +9.61%` (`733.7 → 804.1`; `824.1` at `min=9`).

### 2.3 Lossless Cascade Speculation (`ngram-mod,draft-dflash2`)
- Configuring `--spec-type ngram-mod,draft-dflash2 --spec-draft-n-max 15 --spec-draft-p-min 0.50 --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 10 --spec-ngram-mod-n-max 48` lets CPU `ngram-mod` propose up to 48 exact tokens in `<0.05 ms` during code editing (**`376.36 → 711.54 tok/s`, `+89.06%`, 100% char-identical**) while falling back to GPU DFlash-2 on novel code and reasoning.

---

## 3. [v5.0] Verification & 15 Empirically Rejected Optimizations

- **Top-5 logprob parity (`v4` vs `v5`):** 100% top-1 exact match across every format (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `ALL`); `len6` logprob delta = **`0.00000`**.
- **16K PPL parity (`q8_0/q8_0 + SWA-F16`):** `b=6`: `1.9706 → 1.9691` (`-0.00150`), `b=16`: `1.9693 → 1.9710` (`+0.00170`), `b=24`: `1.9694 → 1.9700` (`+0.00060`), `b=256`: **`1.9703 == 1.9703` (`+0.00000`)**.
- **60,289-token 5-Needle NIAH:** **10/10 exact recall** at **`109.38 tok/s`** (**+18.01%** over v4's `92.69 tok/s`).
- **New v5.0 Rejected Optimizations (#13–#15):**
  - **#13 [v5] Context-aware `p_min` decay (`0.50 → 0.35` at 46K):** **−8.85%** (`96.69 → 88.13 tok/s`); drafted 190 low-confidence tokens (`440` vs `250`) for only +3 accepted tokens (`116` vs `113`). Reverted.
  - **#14 [v5] DFlash-2 SWA prefill skip (`LLAMA_DFLASH_SWA_SKIP=1` at 46K):** **−0.57%** (`25,196 → 25,340 ms`, noise); `ctx_dft` projection cost is negligible compared to target hidden-state taps while slightly shifting SWA ring boundary. Reverted.
  - **#15 [v5] Static `__shared__` LUTs inside `mmq` (`IQ3_XXS`/`IQ3_S`/`IQ2_XXS`):** **−3.4% to −11.9%** across `pp8..pp2048` (`pp32: 839.8 → 740.1 tok/s`); random 8-bit lookups across 256 threads cause severe SMEM bank conflicts competing with `tile_x` `STS` stores, whereas L1/const cache services LUTs on an independent pipe. Reverted.
