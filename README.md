# Blackwell `sm_120a` Lossless IQ/K-Quant & Mixed-Precision Fused CUDA Kernels for `llama.cpp`

> **70.83 tok/s** single-token decode (**~95% of measured GDDR7 bandwidth**) and **176.35 tok/s** code-editing (`ngram-mod`) for a **30B GSQ-RCO model at 128K context** on a single **16 GB RTX 5070 Ti** — with **0.0000 perplexity loss** and **100% character-identical outputs**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#build-from-source-patch)
[![Verification](https://img.shields.io/badge/PPL%20Delta-0.0000%20(Bit--Exact)-brightgreen.svg)](#verification--zero-quality-loss)

📄 **Technical Paper:** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v1.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

| Stage / Test (`-ngl 99 -fa on -ctk f8_e4m3 -ctv f8_e4m3`) | Stock CUDA 12.4 (`sm_90` PTX) | Stock Native `sm_120a` | **Custom Blackwell Kernels** | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| **Idle GPU `tg128`** (`llama-bench`) | 61.80 tok/s | 65.40 ± 0.44 tok/s | **70.83 ± 0.36 tok/s** | **+14.6%** vs CUDA 12.4 · **+8.3%** vs native |
| **Live `llama-server` fresh decode** (160 tok, desktop load) | — | 56.66 tok/s | **63.73 tok/s** | **+12.5%** |
| **Live `llama-server` + `ngram-mod` code edit** (200 tok) | — | 167.81 tok/s | **176.35 tok/s** | **+5.1%** (`145/242` draft acc) |
| **Perplexity (`-b 1 -ub 1`, 100% decode path)** | — | `2.6624 ± 0.34439` | **`2.6624 ± 0.34439`** | **0.0000 delta** (`4.41 → 3.90 s/pass`) |
| **Perplexity (`-b 256 -ub 256`, prefill path)** | — | `2.6546 ± 0.34452` | **`2.6546 ± 0.34452`** | **0.0000 delta** |
| **Deterministic `temp=0` greedy match** (160 + 200 tok) | — | Reference | **100% identical** | Zero drift |

**Why ~71 tok/s is ~95% of physical hardware limits:**  
Although RTX 5070 Ti advertises 896 GB/s nominal GDDR7 bandwidth, a pure 512 MB read-only streaming test ([`benchmarks/bench_stream.cu`](benchmarks/bench_stream.cu)) measures **807.9 GB/s** sustained (90.2%). Reading 9.924 GB of GPU weights alone requires **12.28 ms/tok**, plus ~1.15 ms/tok of mandatory FlashAttention, RMSNorm, RoPE, and FP8 KV writes → **~13.43 ms/tok (~74.4 tok/s)** real silicon ceiling. Our custom kernels reach **14.12 ms/tok (70.83 tok/s = 95.2% of silicon ceiling)**, with fused mixed-precision FFN layers sustaining **755–788 GB/s**.

---

## What's Inside (Full Optimization Stack)

### 1. Custom Blackwell `sm_120a` CUDA Kernels ([`patches/blackwell-sm120-iq-fused.patch`](patches/blackwell-sm120-iq-fused.patch))
1. **Zero-Carry Two's-Complement Sign Negation (`quantize-unpack.cuh`, `vecdotq.cuh`):**  
   All five `IQ2`/`IQ3` LUTs (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) contain strictly nonzero bytes (`[1, 62]`). Replacing Kepler-emulated `__vcmpne4` + `__vsub4` (~14 SASS ops per 4 weights) with `ones = (s4 * 0x00204081u) & 0x01010101u; (grid ^ (ones * 0xFFu)) + ones` cuts sign negation to 5 ops with provably zero carry and bit-exact results.
2. **Aligned 32-Bit Funnelshift Loads (`load_u32x2_b2`):**  
   Replaces 16-bit `LDG.E.U16` sequences on 2-byte-aligned blocks (`IQ3_XXS`, `IQ3_S`, `IQ2_XS`, `Q3_K`) with aligned 32-bit loads + `__funnelshift_r(..., 16)`.
3. **Single-DP4A `Q3_K` Unpacking (`16 → 8` DP4A):**  
   Replaces the auxiliary `0xFCFCFCFC` DP4A pass with carry-free `vil | (((~vh >> i) & 0x01010101u) * 0xFCu)`.
4. **Static `__shared__` LUT Caching (`LDS`) + `MMVQ_PARAMETERS_BLACKWELL` (`mmvq.cu`):**  
   Cooperatively caches `iq3xxs_grid` (1 KB) and `iq3s_grid` (2 KB) in static `__shared__` memory (emitting direct `LDS` rather than generic `LD`, **+1.43 tok/s** proven by ablation), disables `small_k` (`rpb=4` regression on `K=4096`), and sets `rpb = 2` for `IQ2/IQ3/IQ4_XS`.
5. **52/52-Layer Mixed-Precision Fused `FFN_UP + FFN_GATE + SwiGLU` & Dual-Output `attn_q + attn_gate` (`mmvq-mixed.cu`, `fusion.cu`):**  
   In GSQ-RCO mixed-precision GGUFs, **43 of 52 layers** pair different quant types for `ffn_up` and `ffn_gate`, defeating stock `llama.cpp` fusion. `mmvq-mixed.cu` unifies all 11 types (`Q2_0`, `Q2_K`, `Q3_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) onto a common 8-thread / 256-element superblock schedule with canonicalized `(type_a <= type_b)` dispatch and sequential two-K-loop register isolation (`≤ 64` regs, `LOCAL: 0`), removing **~130+ kernel launches/token**.
6. **Fused `unary_mul` + Direct `block_q8_1` Convert Scratch (`unary.cu`, `fusion.cu`):**  
   Writes bit-exact `block_q8_1` scratch rows inside `sigmoid/silu/softplus * x`, eliminating all **52 `quantize_row_q8_1_cuda` launches** before `attn_output` (~20% faster `attn_output`).

### 2. Full-Stack 128K Context + Lossless Speedup Setup (RTX 5070 Ti 16 GB)
- **Native `sm_120a` Build (`scripts/build-sm120-windows.bat`, `scripts/build-sm120-linux.sh`):** Zero PTX JIT cold-start wait (~90s saved).
- **128K Unified FP8 KV Cache (`scripts/start-muse-5070ti.bat`):** `-c 131072 -np 2 --kv-unified -fa on -ctk f8_e4m3 -ctv f8_e4m3`.
- **Zero-VRAM Speculative Decoding (`--spec-type ngram-mod`):** 0 MB VRAM overhead, 2–3× faster code edits (**176.35 tok/s**).
- **Agentic Coding Harness (`configs/pi-models.example.json`):** Ready-to-use `Pi` configuration with `thinkingLevelMap` (`low` / `medium` / `high` / `xhigh`).

---

## Which Models Benefit?

- **Automatic speedup:** Any GGUF model using `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, or `Q3_K` weights; any **dense mixed-precision GGUF** (GSQ-RCO, Unsloth Dynamic, imatrix mixes with `K % 256 == 0`); and any **gated-attention model** (Muse Glimmer, Qwen3-Next, AFMoE).
- **Safe fallback (no regression):** Pure `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `BF16`, or `NVFP4/MXFP4` models run through stock paths untouched. MoE (`MUL_MAT_ID`) models benefit from the `IQ2/IQ3/Q3_K` `vecdotq.cuh` upgrades while keeping `mul_mat_vec_q_moe`.

---

## Quick Start

### Option A: Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)

Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).

**Windows:**
```bat
scripts\build-sm120-windows.bat
```

**Linux:**
```bash
bash scripts/build-sm120-linux.sh
```

### Option B: Prebuilt Windows `ggml-cuda.dll` (CUDA 13.0, `sm_120a`)
Download `ggml-cuda.dll` from [Releases `v1.0.0`](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases) and drop it into a matching `llama.cpp` (`9835ebd`) Windows CUDA 13.0 build directory (keep a backup of your original `ggml-cuda.dll` as `ggml-cuda.dll.stock`).

### Run 128K-Context Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
```

---

## Verification & Zero Quality Loss

Reproduce our zero-drift verification (perplexity at `b=1` & `b=256`, plus deterministic greedy & `ngram-mod` server equality):

```bash
python benchmarks/verify_equivalence.py \
  --model path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --stock-dir path/to/stock-bin \
  --custom-dir path/to/custom-bin
```

Inspect any mixed-precision GGUF's tensor & FFN pair breakdown:
```bash
python benchmarks/inspect_gguf_types.py path/to/model.gguf
```

Measure your own GPU's true read-only GDDR7 bandwidth ceiling:
```bash
nvcc -O3 -arch=sm_120a benchmarks/bench_stream.cu -o bench_stream && ./bench_stream
```

---

## Citation

If this work or patch helps your local Blackwell inference setup:

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Reaching 95\% of Measured GDDR7 Bandwidth on Consumer Blackwell GPUs: Lossless Mixed-Precision IQ/K-Quant CUDA Kernel Fusion and Full-Stack 128K-Context Optimization for 30B LLMs},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
