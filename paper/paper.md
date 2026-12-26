# Breaking the 74 tok/s GDDR7 Wall on 16 GB Blackwell: Lossless Single-/Multi-Token IQ/K-Quant CUDA Kernel Fusion, DFlash-2 Dynamic Drafting, and 128K Scaling (v3.0)

**Author:** Batuhan Erenler  
**Date:** December 2026  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, Blackwell, 70 SMs, 48 MB L2, 896 GB/s nominal GDDR7)  
**Target Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (27.85B params, 9.924 GB GPU weights, 13 mixed quant formats, 128K context) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers, 2048 sliding-window KV)  
**Base Commit:** `ggml-org/llama.cpp` @ `9835ebd` (CUDA Toolkit 13.0.88, Driver 610.88 / CUDA 13.3 runtime)  
**Repository:** https://github.com/batuhanerenler/blackwell-iq-fused-gemv  

---

## Abstract

Deploying 30B-class reasoning and coding models locally on consumer 16 GB GPUs with 128K context windows requires heterogeneous 1.5-to-4-bit quantization such as GSQ-RCO, where 43 of 52 transformer layers pair mismatched quantization formats (`ffn_up->type != ffn_gate->type`). We first establish both the **measured GDDR7 hardware roofline** (**807.9 GB/s** on a 512 MB read-only stream, giving a **~74.4 tok/s** physical single-token ceiling) and the **empirical Shannon entropy bound** across all 8 GSQ-RCO weight formats (**97.25%–99.78% information density**, leaving only **0.22%–2.75%** lossless compression headroom—mathematically proving lossless entropy codecs cannot break the single-token DRAM wall and that multi-token amortization is the sole lossless path beyond 74.4 tok/s).

Building on our strictly lossless Blackwell `sm_120a` kernel suite—which reaches **70.83 ± 0.36 tok/s** idle single-token decode (**95.2%** of measured silicon bandwidth), eliminates v1.0's multi-token register cliff via **single-dequant multi-column (`ncols_dst = 2..8`) IQ kernels** (`REG: 163 → 100` at $n=4$, `241 → 142` at $n=8$), and fuses 52/52-layer mixed-precision FFN and dual attention for `ne11 = 1..2` with **0.00000 perplexity delta across all 7 batch sizes (`b = 1, 2, 3, 4, 6, 8, 256`)**—**v3.0** breaks decisively past the 74.4 tok/s DRAM ceiling inside 16 GB VRAM by pairing our multi-token kernels with **DFlash-2 block-diffusion speculative decoding** and a **confidence-gated dynamic draft cutoff (`--spec-draft-p-min 0.50`)**. Exploiting DFlash-2's 2048-token sliding-window KV cache (**only 90 MiB F16 at 128K `-np 2`**), all **53/53 target layers + 6/6 draft layers** reside 100% on GPU (**15.1–15.3 GiB / 16.3 GiB**, zero CPU offload, zero WDDM spill). Setting `p_min = 0.50` dynamically truncates low-confidence drafts at 4–6 tokens—keeping fresh generation inside our fast `b <= 8` single-dequant `mmvq` kernels—while allowing high-confidence edits to burst to 15-token blocks, delivering **97.4–100.6 tok/s** on zero-context fresh Python coding (+58% to +63% vs `ngram-mod`), **92.9–94.6 tok/s** on fresh Turkish technical prose (+48% to +50%), and **333.3–342.1 tok/s** on code editing (+189% to +197%, **92.7%** acceptance). Finally, we characterize full long-context decode scaling up to **112K filled FP8 KV cache**, demonstrating **74.2% speed retention (`49.11 tok/s`)** thanks to Muse Glimmer's 39 sliding-window / 13 global attention hybrid architecture.

---

## 1. Hardware Roofline & Empirical Shannon Entropy Proof

### 1.1 Measured GDDR7 Read-Only Roofline

| Hardware / Workload Quantity | Value |
| :--- | ---: |
| Advertised GDDR7 peak bandwidth | 896.0 GB/s |
| Measured 512 MB read-only streaming ceiling (`bench_stream.cu`) | **807.9 GB/s (90.2%)** |
| Peak observed GEMV (`IQ4_XS` LM head, 714.4 MB) | 845.6 GB/s |
| Pure DRAM read floor (9.924 GB / 807.9 GB/s) | 12.28 ms/tok |
| Mandatory non-GEMV ops (FlashAttention, FP8 KV, Norm, RoPE, Unary) | ~1.15 ms/tok |
| **True end-to-end physical single-token ceiling** | **~13.43 ms/tok (~74.4 tok/s)** |

### 1.2 GSQ-RCO Byte Distribution & Empirical Shannon Entropy (`benchmarks/measure_entropy.py`)

| Quant Type | GPU GB | % GPU Bytes | Key Field Entropy (`bits / raw`) | Entropy Density | Max Lossless Block Saving |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `IQ3_S` | 2.396 | 24.1% | `q9`: 8.746/9 · `signs`: 7.999/8 · `scale`: 3.319/4 | 97.53% | **2.47%** |
| `IQ3_XXS` | 2.133 | 21.5% | `qs`: 7.823/8 · `ksign`: 7.000/7 · `scale`: 3.389/4 | 97.93% | **2.07%** |
| `IQ2_S` | 1.570 | 15.8% | `q10`: 9.830/10 · `signs`: 8.000/8 · `scale`: 3.498/4 | 97.95% | **2.05%** |
| `Q3_K` | 0.896 | 9.0% | raw bytes: 7.982/8 | 99.78% | **0.22%** |
| `IQ4_XS` | 0.886 | 8.9% | raw bytes: 7.780/8 | 97.25% | **2.75%** |
| `Q2_K` | 0.691 | 7.0% | raw bytes: 7.802/8 | 97.52% | **2.48%** |
| `IQ2_XS` | 0.387 | 3.9% | raw bytes: 7.970/8 | 99.62% | **0.38%** |
| `IQ2_XXS` | 0.242 | 2.4% | raw bytes: 7.958/8 | 99.48% | **0.52%** |

GSQ-RCO lattice weights sit at **97.25%–99.78% of the first-order Shannon bound** (~2.1% byte-weighted ceiling), proving that lossless weight entropy coding cannot meaningfully break the 74.4 tok/s DRAM ceiling and that **amortizing each 9.924 GB read across $n \ge 2$ verified tokens** is the sole lossless path past it.

---

## 2. Custom Blackwell `sm_120a` Kernel Suite (v1.0 + v2.0)

1. **Zero-Carry Two's-Complement Sign Negation (`quantize-unpack.cuh`, `vecdotq.cuh`):** Verified positivity (`[1, 62]`) across all five `IQ2/IQ3` LUTs replaces Kepler-emulated `__vcmpne4`/`__vsub4` (~14 ops) with 5 ops (`max_abs_err = 0.0`).
2. **Aligned 32-Bit Funnelshift Loads (`load_u32x2_b2`), Single-DP4A `Q3_K` (`16 → 8`), & Streaming `Q2_K` (`REG: 56 → 55`).**
3. **Static `__shared__` LUT Caching (`LDS`) + `MMVQ_PARAMETERS_BLACKWELL`:** Stages `iq3xxs_grid` (1 KB), `iq3s_grid` (2 KB), and `iq2xxs_grid` (2 KB, `REG: 63 → 56`) into static SMEM across `ncols_dst = 1..8`; disables `small_k`; uses `rpb = 2` on `IQ2/IQ3/IQ4_XS`.
4. **Single-Dequant Multi-Column Kernels (`vec_dot_*_multi<ncols_dst>`):** Keeps only two weight registers (`w0, w1`) live while executing `DP4A` across all `ncols_dst` activation columns, cutting dequantization ALU up to 8× and dropping `IQ3_XXS` registers `163 → 100` ($n=4$) and `241 → 142` ($n=8$), `LOCAL: 0`.
5. **Hybrid Multi-Token Mixed-Precision FFN & Dual Attention (`mmvq-mixed.cu`, `fusion.cu`):** Fused 52/52-layer `FFN_UP+GATE+SwiGLU` and dual `attn_q+attn_gate` for `ne11 = 1..2` (thread-first FP32 reduction matching Stock to **0.00000 PPL**), handing `ne11 = 3..8` to single-dequant `mmvq.cu`.
6. **Fused `unary_mul` + Inline `block_q8_1` Scratch (`unary.cu`):** Eliminates 52 `quantize_row_q8_1_cuda` launches before `attn_output`.

---

## 3. Single- & Multi-Token Kernel Results and Zero-Drift Verification

| Workload / Batch Size (`f8_e4m3` KV) | Stock `sm_120a` | Custom v1.0 | **Custom v2/v3** | Gain vs Stock | Gain vs v1 | Exact Parity (`Stock == v2/v3`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Idle GPU `tg128` (`llama-bench`) | 65.40 ± 0.44 | 70.83 ± 0.36 | **70.83 ± 0.36** | **+8.3%** (+14.6% C12.4) | 0.0% | **95.2%** of 74.4 ceiling |
| PPL `b=1` (256-tok steady-state) | 4.01 s (63.8 t/s) | 3.78 s (67.7 t/s) | **3.83 s (66.8 t/s)** | +4.7% | −1.3% | `2.6624 ± 0.34439` (**0.00000**) |
| PPL `b=2` (256-tok steady-state) | 2.14 s (119.6 t/s) | 2.29 s (111.8 t/s) | **2.09 s (122.5 t/s)** | **+2.4%** | **+9.6%** | `2.6385 ± 0.34002` (**0.00000**) |
| PPL `b=3` (256-tok steady-state) | 1.68 s (152.4 t/s) | 1.89 s (135.4 t/s) | **1.55 s (165.2 t/s)** | **+8.4%** | **+21.9%** | `2.6551 ± 0.34396` (**0.00000**) |
| PPL `b=4` (256-tok steady-state) | 1.44 s (177.8 t/s) | 1.70 s (150.6 t/s) | **1.36 s (188.2 t/s)** | **+5.9%** | **+25.0%** | `2.6624 ± 0.34700` (**0.00000**) |
| PPL `b=6` (256-tok steady-state) | 1.12 s (228.6 t/s) | 1.36 s (188.2 t/s) | **1.11 s (230.6 t/s)** | **+0.9%** | **+22.5%** | `2.6508 ± 0.34479` (**0.00000**) |
| PPL `b=8` (256-tok steady-state) | 0.96 s (266.7 t/s) | 1.20 s (213.3 t/s) | **0.91 s (281.3 t/s)** | **+5.5%** | **+31.9%** | `2.6503 ± 0.34465` (**0.00000**) |
| PPL `b=256` (prefill) | 0.21 s | 0.21 s | **0.23 s** | — | — | `2.6546 ± 0.34452` (**0.00000**) |
| Live Server Fresh (160 tok, `temp=0`) | 59.65 tok/s | 65.95 tok/s | **65.76 tok/s** | **+10.2%** | −0.3% | **100% char-identical** |
| Live Server `ngram-mod` Edit (200 tok) | 203.44 tok/s | 211.31 tok/s | **223.03 tok/s** | **+9.6%** | **+5.5%** | **100% char-identical** |
| Live Server Concurrent `-np 2` (320 tok) | 102.85 tok/s | 91.20 tok/s | **106.91 tok/s** | **+3.9%** | **+17.2%** | Dual-slot aggregate |

---

## 4. [v3.0] Breaking the 74.4 tok/s Wall: DFlash-2 + `p_min` Dynamic Cutoff & 112K Scaling

### 4.1 16 GB VRAM Fit at 128K Context (`-np 2 --kv-unified`)
`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 2.8B params, 5 layers, `block_size=16`, target feature layers `[2,14,26,38,50]`) applies a **2048-token sliding window on all 5 layers**. With `-ctkd f16 -ctvd f16` (FP8 KV is unsupported for `dflash` architecture), total draft KV allocation is only **90 MiB** (plus 260 MiB 5-layer feature buffer and shared 464 MiB compute buffer). Under `--fit on --fit-target 512`, **53/53 target layers + 6/6 draft layers** remain 100% on GPU at **15.11–15.29 GiB / 16.30 GiB** (~706–934 MiB free), matching 16K-context throughput to within 1% (zero Windows WDDM RAM spill).

### 4.2 Confidence-Gated Dynamic Cutoff (`--spec-draft-p-min`) Sweep (512 Tokens, 128K `-np 2`)

| Configuration (`draft-dflash`, `n_max=15`) | Fresh Python (`fresh_code`) | Fresh Turkish (`fresh_tr`) | Code Editing (`code_edit`) | Acceptance (`Code / TR / Edit`) |
| :--- | ---: | ---: | ---: | :--- |
| Baseline `none` (no speculative) | 68.26 tok/s | 65.49 tok/s | 66.25 tok/s | — |
| Baseline `ngram-mod` (v2.0 default) | 61.84 tok/s | 62.94 tok/s | 115.34 tok/s | `18.8% / 18.8% / 80.3%` |
| DFlash-2 `n_max=7, p_min=0.00` | 94.76 tok/s | 99.65 tok/s | 129.60 tok/s | `35.1% / 36.4% / 53.0%` |
| DFlash-2 `n_max=15, p_min=0.00` | 91.25 tok/s | 85.76 tok/s | 235.31 tok/s | `17.5% / 16.1% / 59.9%` |
| DFlash-2 `n_max=15, p_min=0.30` | 88.26 tok/s | 80.33 tok/s | 335.21 tok/s | `26.4% / 25.3% / 89.1%` |
| **DFlash-2 `n_max=15, p_min=0.50` (optimal)** | **97.43–100.57 tok/s** | **92.88–94.58 tok/s** | **333.28–342.09 tok/s** | **`52.2% / 46.5% / 92.7%`** |
| DFlash-2 `n_max=15, p_min=0.60` | 100.05 tok/s | 86.00 tok/s | 240.29 tok/s | `61.8% / 65.0% / 93.4%` |
| DFlash-2 `n_max=15, p_min=0.80` | 83.16 tok/s | 90.66 tok/s | 325.64 tok/s | `85.1% / 80.2% / 98.5%` |

### 4.3 Back-to-Back Kernel Synergy Under DFlash-2 (`n_max=15, p_min=0.50`)

| CUDA Backend (`ggml-cuda.dll`) | Fresh Python | Fresh Turkish | Code Editing | Draft Acceptance (All 3 Identical!) |
| :--- | ---: | ---: | ---: | :--- |
| Stock Native `sm_120a` | 96.82 tok/s | 91.85 tok/s | 333.94 tok/s | `354/678` · `347/747` · `473/510` |
| Custom v1.0 | 89.67 tok/s (**−7.4%**) | 86.88 tok/s (**−5.4%**) | 338.47 tok/s | `354/678` · `347/747` · `473/510` |
| **Custom v2/v3 (Single-Dequant)** | **98.00 tok/s (+9.3% v1)** | **92.95 tok/s (+7.0% v1)** | **339.90 tok/s (+1.8% Stk)** | **`354/678` · `347/747` · `473/510`** |

Because `p_min=0.50` dynamically lands fresh-token verification batches in `b = 4..8`, v1.0 suffered a **−7.4% regression** from its multi-column register cliff (`REG: 163/241`), while our single-dequant kernels recover **+9.3% over v1.0** and beat Stock across every workload with **100% identical draft acceptance counts**.

### 4.4 Full Long-Context Scaling (`0 → 112K` Filled KV Cache)

| Filled KV Depth (`llama-bench -d`, `-fa 1 -ctk f8_e4m3 -ctv f8_e4m3`) | `0` | `4,096` | `16,384` | `32,768` | `65,536` | `114,688` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single-token `tg64` (tok/s)** | **66.19 ± 1.66** | **63.50 ± 1.57** | **61.45 ± 1.45** | **60.35 ± 1.67** | **54.47 ± 1.46** | **49.11 ± 1.91** |
| **Throughput Retained** | 100.0% | **95.9%** | **92.8%** | **91.2%** | **82.3%** | **74.2%** |

Muse Glimmer's 39 sliding-window + 13 global attention layers combined with FP8 FlashAttention retain **91.2% of empty-context speed at 32K** and **74.2% at 112K filled tokens** inside 16 GB VRAM.

---

## 5. Eleven Empirically Rejected Optimizations on Blackwell `sm_120a`

| Rejected Candidate | Measured Impact | Hardware Root Cause on RTX 5070 Ti (`sm_120a`) |
| :--- | ---: | :--- |
| Runtime ternary `use_smem ? s_lut : g_lut` | −2.09 tok/s | Forces generic `LD` instead of direct `LDS` |
| Disabling SMEM LUT (`use_smem_iq3_lut=false`) | −1.43 tok/s | L1 cache thrashing with weight stream + 8× variance |
| `IQ2_S` 8 KB shared-memory LUT | −23.5% | Cooperative 8 KB/CTA copy outweighs L1 hit savings |
| `small_k=true` (`rpb=4`) on `K=4096` (`IQ3_S`) | −51.0% | Register pressure doubles; SM occupancy collapses |
| Cache-line `prefetch.global.L2` | −0.86 tok/s | Extra prefetch ops compete for GDDR7 issue slots |
| Coarse 32-row/CTA mixed FFN (624 CTAs) | −3.33 tok/s | 80–96 regs (2–3 CTAs/SM), tail wave on 70 SMs, DRAM bank thrash |
| 1-warp/row 4-row/CTA mixed FFN | −2.28 tok/s | Narrower 4-block/iter bursts lose GDDR7 row coalescing |
| 4-row/CTA 2×2-pass cooperative mixed FFN | −2.45 tok/s | Extra `__syncthreads()` & loop state outweigh LUT sharing |
| **[v2] L2-atomic inline `block_q8_1` in FFN** | **−10.7%** (`64.3→57.4`) | 519,168 `MEMBAR.GL`+`atomicAdd` stalls (~2.0 ms) vs 52 tiny 3 µs L2 quant kernels (~0.15 ms) |
| **[v2] Multi-column `Q2_K`/`Q3_K` `vec_dot_multi`** | **−8.9%** (`pp8`) | `sumf_d[8]+sumf_m[8]` blows registers `122→194` ($n=4$), `168→254` ($n=8$) |
| **[v2] `rpb=1` mixed FFN at `n >= 3`** | **−12.3%** (`pp4`) | Halved weight ILP & 2× activation loads vs `rpb=2`; solved by hybrid `n <= 2` dispatch |
