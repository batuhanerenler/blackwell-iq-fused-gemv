# Full-Stack 16 GB Blackwell LLM Inference (v4.0): Lossless IQ/K-Quant Kernel Fusion, Native Quantized Tensor Core MMA FlashAttention, Hybrid SWA-F16 KV, and DFlash-2 Dynamic Drafting

**Author:** Batuhan Erenler  
**Date:** December 2026  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, Blackwell, 70 SMs, 48 MB L2, 896 GB/s nominal GDDR7)  
**Target Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (27.85B params, 9.924 GB GPU weights, 13 mixed quant formats, 39 SWA + 13 Global layers, 16:1 GQA) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers, 2048 SWA KV)  
**Base Commit:** `ggml-org/llama.cpp` @ `9835ebd` (CUDA Toolkit 13.0.88, Driver 610.88 / CUDA 13.3 runtime)  
**Repository:** https://github.com/batuhanerenler/blackwell-iq-fused-gemv  

---

## Abstract

Deploying 30B-class reasoning and coding models locally on consumer 16 GB GPUs with 128K–256K context windows hits three successive bottlenecks: (1) heterogeneous 1.5-to-4-bit weight dequantization & mixed-precision fusion (addressed in v1–v2, reaching **70.83 ± 0.36 tok/s** single-token decode = **95.2%** of the measured **807.9 GB/s** GDDR7 ceiling, with **0.00000 PPL parity across `b = 1..256`** and empirical proof of **97.25%–99.78%** Shannon entropy density), (2) the single-token 74.4 tok/s DRAM bandwidth wall (broken in v3 via **DFlash-2 block-diffusion speculative decoding** with `--spec-draft-p-min 0.50`, delivering **100.6 / 94.6 / 342.1 tok/s** at 128K `-np 2`), and (3) **long-context KV cache bandwidth & precision degradation**.

In **v4.0**, profiling 64K filled context on Muse Glimmer (`gqa_ratio = 16`) uncovered a severe upstream `llama.cpp` FlashAttention bottleneck: `fattn-mma-f16` only accepts native `F16` KV cache, forcing `f8_e4m3` to copy the entire 416–832 MB KV cache into a temporary `F16` buffer on every token (**5× GDDR7 traffic**, running slower than `F16`: `56.70` vs `61.21 tok/s`) and forcing `q8_0`/`q4_0` into scalar `fattn-vec` (**10–19× bandwidth inefficiency**: `46.60–48.78 tok/s`). We resolve this with two complementary innovations:
1. **Native In-Tile Dequantization inside Double-Buffered Tensor Core MMA FlashAttention (`fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `fattn-mma-quant-*.cu`):** Loads `F8_E4M3` (hardware `__nv_cvt_fp8x2_to_halfraw2`), `Q8_0`, and `Q4_0` directly from GDDR7 into swizzled shared memory (`STS.128`), eliminating temporary F16 scratch allocations (**~800 MiB VRAM saved**) and achieving **`+0.00000` exact 16K perplexity parity** vs stock across all four KV formats while speeding up 64K decode by **+9.6% to +24.4%** and 112K decode by **+19.1%** (`49.11 → 58.47 tok/s` for `f8_e4m3`; `56.44 tok/s` for `q8_0`).
2. **Hybrid SWA-F16 KV Precision (`LLAMA_KV_SWA_F16=1` in `src/llama-kv-cache-iswa.cpp`):** Upgrades all 39 sliding-window layers (`window = 2048`, including all 5 DFlash-2 feature layers `[2, 14, 26, 38, 50]`) to lossless `F16` for only **+88 MiB**, eliminating 156 Walsh-Hadamard rotation launches/token and bringing 16K perplexity for `q8_0/q8_0` (**`1.1986`**) and `q8_0/q4_0` (**`1.1987`**) to full lossless `F16` parity (`1.1991`) while cutting `q4_0/q4_0` error by **69%** (`+0.0055 → +0.0017`).

On a 47,370-token 5-needle NIAH benchmark with live DFlash-2, v4.0 **`q8_0/q8_0 + SWA-F16`** reaches **181.30 tok/s** (**+21.3%** vs v3 `q8_0`, **10/10 exact recall**), while reclaimed VRAM allows **192K (`q8_0/q4_0`) and 256K (`q4_0/q4_0`) unified `-np 2` + DFlash-2** to fit 100% on a single 16 GB RTX 5070 Ti with **1.4–1.5 GiB free**. We also document **12 empirical negative ablations**, including upstream numerical drift in `DKQ=128 ncols2=16`.

---

## 1. Hardware Roofline & Empirical Shannon Entropy Proof (v1–v2)

- **Measured GDDR7 read-only ceiling (`bench_stream.cu`, 512 MB):** **807.9 GB/s** (90.2% of 896 GB/s nominal) → **~74.4 tok/s** physical single-token ceiling for 9.924 GB GPU weights.
- **Empirical Shannon entropy (`measure_entropy.py`):** All 8 GSQ-RCO weight formats sit at **97.25%–99.78% entropy density** (`IQ3_S`: 97.53%, `IQ3_XXS`: 97.93%, `IQ2_S`: 97.95%, `Q3_K`: 99.78%, `IQ4_XS`: 97.25%, `Q2_K`: 97.52%, `IQ2_XS`: 99.62%, `IQ2_XXS`: 99.48%), leaving only **0.22%–2.75%** lossless compression headroom and proving multi-token amortization is the sole lossless path past 74.4 tok/s.

---

## 2. Weight Kernel Fusion & DFlash-2 Dynamic Drafting (v1–v3)

- **Zero-carry 5-op sign negation**, **aligned 32-bit funnelshift loads**, **single-DP4A `Q3_K`**, **static `__shared__` LUTs (`IQ3_XXS`, `IQ3_S`, `IQ2_XXS`)**, **`rpb=2` 52/52 mixed-precision FFN + dual attention (`ne11=1..2`)**, and **single-dequant multi-column (`b=2..8`) IQ kernels** (`REG: 163 → 100` at $n=4$, `241 → 142` at $n=8$):
  - Idle `tg128`: `61.80` (CUDA 12.4) → `65.40` (Stock `sm_120a`) → **`70.83 ± 0.36 tok/s`** (**95.2%** of ceiling).
  - Steady-state `b=1..8` PPL parity: **0.00000 delta** across `b = 1, 2, 3, 4, 6, 8, 256`; up to **+8.4% vs Stock** and **+31.9% vs v1.0** (`pp8 = 289.58 tok/s`).
- **DFlash-2 + `--spec-draft-p-min 0.50` (128K `-np 2`):** Dynamically truncates uncertain fresh drafts into our fast `b <= 8` single-dequant kernels (**100.57 tok/s** fresh Python, **94.58 tok/s** fresh Turkish) while allowing high-confidence code edits to burst to 15-token blocks (**342.09 tok/s**, 92.7% acc). Under DFlash-2, v1.0 regressed **−7.4%** due to its `b=4..8` register cliff while single-dequant kernels recovered **+9.3% over v1.0** with 100% identical draft acceptance (`354/678`, `347/747`, `473/510`).

---

## 3. [v4.0] Long-Context KV Cache Diagnosis & Architecture

### 3.1 Root-Cause Discovery at 64K Depth
On Muse Glimmer (`DKQ=DV=128`, `head_count=32`, `head_count_kv=2`, `gqa_ratio=16`, 39 SWA `window=2048` + 13 global layers), baseline 64K decode (`tg64 @ d65536`) revealed an inversion:

| KV Type (v3 Baseline, 64K) | Global KV Read | Measured `tg64 @ 64K` | Extra Latency vs `d=0` | Theoretical GDDR7 Time | Bandwidth Waste |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `f16 / f16` | 832 MiB | **61.21 tok/s** | +1.23 ms | 1.03 ms | **1.2× (near peak)** |
| `f8_e4m3 / f8_e4m3` | 416 MiB | 56.70 tok/s | +2.52 ms | 0.51 ms | **4.9× slower** |
| `q8_0 / q8_0` | 442 MiB | 48.78 tok/s | +5.40 ms | 0.55 ms | **9.8× slower** |
| `q4_0 / q4_0` | 234 MiB | 48.52 tok/s | +5.51 ms | 0.29 ms | **19.0× slower** |
| `q8_0 / q4_0` | 338 MiB | 46.60 tok/s | +6.36 ms | 0.42 ms | **15.1× slower** |

**Root cause in `fattn.cu` + `fattn-common.cuh`:** `fattn-mma-f16` only instantiated `GGML_TYPE_F16`. Consequently: (a) `f8_e4m3` (and `q8_0`/`q4_0` during `Q->ne[1] >= 3` DFlash-2 steps) executed `to_fp16` on the **entire** KV cache into a temporary F16 VRAM buffer (`416 MB read + 832 MB write + 832 MB read = 5× traffic` + ~800 MiB extra VRAM), and (b) `q8_0`/`q4_0` at `Q->ne[1] <= 2` fell back to scalar `fattn-vec`.

### 3.2 Native In-Tile Dequantization in Tensor Core MMA FlashAttention
1. **FP8 E4M3 (`uint16_t` pair → `half2`) Tile Loader:** Coalesced 64-bit `LDG.E.64` loads 8 FP8 values → 4× hardware `__nv_cvt_fp8x2_to_halfraw2` → 16-byte swizzled `STS.128` directly into `tile_K` / `tile_V`.
2. **Swizzled `Q8_0` & `Q4_0` Tile Loaders:** Extended `flash_attn_load_tile_dequant` with `use_swizzle` and `use_sparse`, writing bank-conflict-free swizzled `half2` tiles directly into `tile_K` / `tile_V`.
3. **Race-Free Double-Buffered (`nstages=2`) Pipeline & Zero Scratch Allocation:** `tile_K` and `tile_V` remain separate shared-memory buffers with L2 tile rotation enabled (`need_f16_K = (type_K == F16)`, `need_f16_V = (type_V == F16)`), eliminating the entire temporary F16 scratch buffer (~800 MiB reclaimed) across 6 native `DKQ=128` pairs: `(F8_E4M3,F8_E4M3)`, `(Q8_0,Q8_0)`, `(Q8_0,Q4_0)`, `(Q4_0,Q4_0)`, `(F16,F8_E4M3)`, `(F16,Q4_0)`.

### 3.3 Hybrid SWA-F16 KV Precision (`LLAMA_KV_SWA_F16=1`)
In `src/llama-kv-cache-iswa.cpp`, `llama_kv_cache_iswa` constructs two independent `llama_kv_cache` objects (`kv_base` for 13 global layers, `kv_swa` for 39 sliding-window layers). Enabling `LLAMA_KV_SWA_F16=1` upgrades `kv_swa` to lossless `F16/F16` (+88 MiB total), which:
- Removes all KV quantization noise across **75% of transformer layers** (including **all 5 DFlash-2 feature-extraction layers `[2, 14, 26, 38, 50]`**),
- Eliminates **39 × 4 = 156 Walsh-Hadamard rotation kernel launches per token**,
- Uses native `cp.async` F16 Tensor Core MMA on all 39 SWA layers while keeping global layers compressed (`Q8_0` / `Q4_0` / `F8_E4M3`).

---

## 4. [v4.0] Experimental Verification

### 4.1 16K Perplexity Parity (`SWA_F16=0`), Intelligence Gain (`SWA_F16=1`), & 0/64K/112K Scaling

| KV Format (`fa=1`, RTX 5070 Ti 16 GB) | 16K PPL (`SWA=0` vs v3) | **16K PPL (`SWA=1`)** | `d=0` | `d=64K` (vs v3) | `d=112K` (vs v3 FP8) | **47K NIAH + DFlash-2** (10/10) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `f16 / f16` (lossless ref) | `1.19910` (`+0.00000`) | `1.19910` | 66.19 | 61.21 | — | 195.94 tok/s (82.2%) |
| v3 `f8_e4m3 / f8_e4m3` | `1.20030` (baseline) | — | 66.19 | 56.70 | 49.11 | 174.36 tok/s (75.3%) |
| v4 `f8_e4m3 / f8_e4m3 + SWA-F16` | `1.20030` (**`+0.00000`**) | `1.20000` | **69.42** | **62.15 (+9.6%)** | **58.47 (+19.1%)** | 159.48 tok/s (68.7%) |
| **v4 `q8_0 / q8_0 + SWA-F16`** | `1.19930` (**`+0.00000`**) | **`1.19860` (F16 eq.)** | **68.61** | **58.79 (+20.5%)** | **56.44 (+14.9%)** | **181.30 tok/s (+21.3% vs v3 q8)** |
| **v4 `q8_0 / q4_0 + SWA-F16`** | `1.20020` (**`+0.00000`**) | **`1.19870` (F16 eq.)** | **68.39** | **57.95 (+24.4%)** | **53.02 (+8.0%)** | **160.01 tok/s (+11.5% vs v3)** |
| **v4 `q4_0 / q4_0 + SWA-F16`** | `1.20460` (**`+0.00000`**) | `1.20080` *(−69% err)* | **69.01** | **56.69 (+16.8%)** | **52.82 (+7.6%)** | 148.14 tok/s (69.5%) |

### 4.2 128K / 192K / 256K Unified Context (`-np 2`) + DFlash-2 Fit in 16 GB VRAM

| v4.0 Mode (`SWA_F16=1`, `--fit on`, DFlash-2 `p_min=0.50`) | Layers Offloaded | Global / SWA / Draft KV | Total VRAM (Free) | Fresh Code (`512t`) |
| :--- | :--- | :--- | :--- | ---: |
| **128K `-np 2` (`q8_0 / q8_0`)** | 53/53 + 6/6 GPU | 884 / 176 / 90 MiB | **14.49 GiB (1.51 GiB free)** | 98.36 tok/s |
| **128K `-np 2` (`q8_0 / q4_0`)** | 53/53 + 6/6 GPU | 676 / 176 / 90 MiB | **14.32 GiB (1.68 GiB free)** | 98.56 tok/s |
| **192K `-np 2` (`q8_0 / q4_0`)** | 53/53 + 6/6 GPU | 1014 / 176 / 90 MiB | **14.62 GiB (1.38 GiB free)** | 99.02 tok/s |
| **256K `-np 2` (`q4_0 / q4_0`)** | 53/53 + 6/6 GPU | 936 / 176 / 90 MiB | **14.54 GiB (1.46 GiB free)** | 100.49 tok/s |

---

## 5. Twelve Empirically Rejected Optimizations on Blackwell `sm_120a`

Includes all 11 v1–v2 negative ablations plus **#12 [v4] `DKQ=128 ncols2=16` single-pass GQA MMA**: despite compiling cleanly, `ncols2=16` on `DKQ=128` introduced upstream numerical drift (`+0.0002` on `f16`, `−0.0075` on `f8_e4m3`, `+0.0086` on `q8_0` at 4K PPL) with zero 64K speedup (`59.31` vs `59.55 tok/s`). Reverting `ncols2_max(128) = 8` restored **exact `+0.00000` parity across all four KV formats** at equal speed.
