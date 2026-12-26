# Blackwell `sm_120a` Lossless Single- & Multi-Token IQ/K-Quant Fused CUDA Kernels for `llama.cpp` (v2.0)

> **70.83 tok/s** single-token decode (**95.2% of measured GDDR7 bandwidth**), **223.03 tok/s** live `ngram-mod` code-editing, **289.58 tok/s** at `batch=8`, and **106.91 agg tok/s** concurrent `-np 2` serving for a **30B GSQ-RCO model at 128K context** on a single **16 GB RTX 5070 Ti** — with **0.00000 perplexity loss across every batch size (`b = 1, 2, 3, 4, 6, 8, 256`)** and **100% character-identical outputs**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/PPL%20Delta-0.00000%20(b%3D1..256)-brightgreen.svg)](#verification--zero-quality-loss)

📄 **Technical Paper (v2.0 with Vector Figures):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v2.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## What's New in v2.0

1. **Single-Dequant Multi-Column (`ncols_dst = 2..8`) IQ Kernels:** Unpacks each weight block **once** (only 2 live weight registers `w0, w1` at a time) and dots against all `ncols_dst` activation columns across `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ4_XS` — eliminating v1.0's multi-token register explosion (`REG: 163 → 100` at `b=4`, `241 → 142` at `b=8`, **below Stock's `111/158`**!) and lifting `b=2..8` throughput by **+9.6% to +31.9% over v1.0** (**+2.4% to +8.4% over Stock**).
2. **`rpb = 2` Hybrid Mixed-Precision Dispatch (`ne11 = 1..2` Fused + `ne11 = 3..8` Single-Dequant MMVQ):** Fuses 52/52-layer mixed-precision `FFN_UP + FFN_GATE + SwiGLU` and dual-output `attn_q + attn_gate` for both `b = 1` and `b = 2` (`-np 2` jumps **+17.2% over v1.0** to **106.91 agg tok/s**), with exact thread-first FP32 reduction matching Stock to **0.00000 PPL**.
3. **`IQ2_XXS` 2 KB Static `__shared__` LUT (`LDS`) + Streaming `Q2_K` Registers:** Cuts `IQ2_XXS` registers `63 → 56` and `Q2_K` `56 → 55` with `LOCAL: 0`.
4. **Empirical Shannon Entropy Proof (`benchmarks/measure_entropy.py`):** Measured directly across all 8 GSQ-RCO weight formats of the 9.924 GB model: weights already sit at **97.25%–99.78% of the Shannon bound** (only **0.22%–2.75%** theoretical lossless headroom), proving lossless entropy codecs cannot break the 74.4 tok/s DRAM wall and that multi-token amortization is the sole lossless path beyond it.
5. **11 Empirical Negative Ablations on `sm_120a`:** Including why a CUDA-Graph-safe L2-atomic inline `block_q8_1` FFN scratch writer lost **−10.7%** (519,168 `MEMBAR.GL` + `atomicAdd` stalls ≈ 2.0 ms vs 52 tiny 3 µs L2 quant kernels ≈ 0.15 ms).

---

## Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### Single-Token Idle Ceiling & Live Server

| Test (`-ngl 99 -fa on -ctk f8_e4m3 -ctv f8_e4m3`) | Stock CUDA 12.4 (`sm_90` PTX) | Stock Native `sm_120a` | Custom v1.0 | **Custom v2.0** | Gain |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Idle GPU `tg128`** (`llama-bench`) | 61.80 tok/s | 65.40 ± 0.44 | 70.83 ± 0.36 | **70.83 ± 0.36** | **+14.6%** vs CUDA 12.4 · **95.2%** of ceiling |
| **Live `llama-server` fresh decode** (160 tok, `temp=0`) | — | 59.65 tok/s | 65.95 tok/s | **65.76 tok/s** | **+10.2%** vs Stock · 100% char-identical |
| **Live `llama-server` + `ngram-mod` code edit** (200 tok) | — | 203.44 tok/s | 211.31 tok/s | **223.03 tok/s** | **+9.6%** vs Stock · **+5.5%** vs v1 (`154/201` acc) |
| **Live `llama-server` concurrent `-np 2`** (320 tok) | — | 102.85 tok/s | 91.20 tok/s | **106.91 tok/s** | **+3.9%** vs Stock · **+17.2%** vs v1 |

### Multi-Token Steady-State & Zero-Drift Perplexity (`llama-perplexity -c 256 --chunks 2`)

| Batch (`-b = -ub`) | Stock `sm_120a` | Custom v1.0 | **Custom v2.0** | v2 vs Stock | v2 vs v1 | Perplexity (`Stock == v2`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`b = 1`** | 4.01 s (63.8 t/s) | 3.78 s (67.7 t/s) | **3.83 s (66.8 t/s)** | +4.7% | −1.3% | `2.6624 ± 0.34439` (**0.00000**) |
| **`b = 2`** | 2.14 s (119.6 t/s) | 2.29 s (111.8 t/s) | **2.09 s (122.5 t/s)** | **+2.4%** | **+9.6%** | `2.6385 ± 0.34002` (**0.00000**) |
| **`b = 3`** | 1.68 s (152.4 t/s) | 1.89 s (135.4 t/s) | **1.55 s (165.2 t/s)** | **+8.4%** | **+21.9%** | `2.6551 ± 0.34396` (**0.00000**) |
| **`b = 4`** | 1.44 s (177.8 t/s) | 1.70 s (150.6 t/s) | **1.36 s (188.2 t/s)** | **+5.9%** | **+25.0%** | `2.6624 ± 0.34700` (**0.00000**) |
| **`b = 6`** | 1.12 s (228.6 t/s) | 1.36 s (188.2 t/s) | **1.11 s (230.6 t/s)** | **+0.9%** | **+22.5%** | `2.6508 ± 0.34479` (**0.00000**) |
| **`b = 8`** | 0.96 s (266.7 t/s) | 1.20 s (213.3 t/s) | **0.91 s (281.3 t/s)** | **+5.5%** | **+31.9%** | `2.6503 ± 0.34465` (**0.00000**) |
| **`b = 256`** | 0.21 s | 0.21 s | **0.23 s** | — | — | `2.6546 ± 0.34452` (**0.00000**) |

In standalone `llama-bench`, deployed v2.0 achieves **`pp2 = 124.54 ± 8.79`**, **`pp4 = 202.34 ± 12.78`**, and **`pp8 = 289.58 ± 8.84 tok/s`**.

---

## Which Models Benefit?

- **Automatic speedup:** Any GGUF using `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ4_XS`, `Q3_K`, or `Q2_K` weights (both single-token decode and speculative/batched `b = 2..8`); any **dense mixed-precision GGUF** (GSQ-RCO, Unsloth Dynamic, imatrix mixes with `K % 256 == 0`); and any **gated-attention model** (Muse Glimmer, Qwen3-Next, AFMoE).
- **Safe fallback (no regression):** Pure `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `BF16`, or `NVFP4/MXFP4` models run through stock paths untouched. MoE (`MUL_MAT_ID`) models benefit from all `vecdotq.cuh` single- and multi-column IQ upgrades while preserving `mul_mat_vec_q_moe`.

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
Download `ggml-cuda.dll` (43.3 MB, SHA256: `737A8FDA706DF6115750AA032A81EDF2FD09D86938216912FA6DE3E593A20057`) from [Releases `v2.0.0`](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases) and drop it into a matching `llama.cpp` (`9835ebd`) Windows CUDA 13.0 build directory.

### Run 128K-Context Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
```

---

## Verification & Zero Quality Loss

Reproduce multi-batch perplexity parity (`b = 1, 2, 3, 4, 6, 8, 256`) plus live greedy & `ngram-mod` server equality:
```bash
python benchmarks/verify_equivalence.py \
  --model path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --stock-dir path/to/stock-bin \
  --custom-dir path/to/custom-bin
```

Measure empirical Shannon entropy & theoretical lossless compression headroom on any GGUF:
```bash
python benchmarks/measure_entropy.py path/to/model.gguf
```

Measure your GPU's true read-only GDDR7 bandwidth ceiling:
```bash
nvcc -O3 -arch=sm_120a benchmarks/bench_stream.cu -o bench_stream && ./bench_stream
```

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Reaching 95\% of Measured GDDR7 Bandwidth and Beyond: Lossless Single- and Multi-Token Mixed-Precision IQ/K-Quant CUDA Kernel Fusion on Consumer Blackwell GPUs (v2.0)},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
