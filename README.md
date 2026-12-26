# Blackwell `sm_120a` Lossless IQ/K-Quant Fused CUDA Kernels & DFlash-2 Stack for `llama.cpp` (v3.0)

> **100.6 tok/s** zero-context fresh Python coding, **94.6 tok/s** fresh multilingual prose, **342.1 tok/s** live code editing, **70.83 tok/s** raw single-token decode (**95.2% of measured GDDR7 bandwidth**), and **49.1 tok/s at 112K filled context** for a **30B GSQ-RCO model at 128K context (`-np 2`)** on a single **16 GB RTX 5070 Ti** — **100% GPU-resident** with **0.00000 perplexity loss across every batch size (`b = 1, 2, 3, 4, 6, 8, 256`)**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/PPL%20Delta-0.00000%20(b%3D1..256)-brightgreen.svg)](#verification--zero-quality-loss)

📄 **Technical Paper (v3.0 with 4 Native Vector Figures):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v3.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## What's New in v3.0

1. **Breaking the 74.4 tok/s DRAM Wall Inside 16 GB VRAM — DFlash-2 Block-Diffusion Speculative Decoding + `--spec-draft-p-min 0.50`:**  
   Because every layer of `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers, `block_size=16`) uses a 2048-token sliding window, its F16 KV cache requires only **90 MiB** even at **128K unified context (`-np 2`)** — allowing **all 53/53 target layers + 6/6 DFlash-2 layers** to fit 100% on a single 16 GB RTX 5070 Ti (**15.1–15.3 GiB used**, zero CPU offload, zero WDDM spill; requires `-ctkd f16 -ctvd f16` as `dflash` does not support FP8 KV).
2. **Dynamic Cutoff Synergy (`--spec-draft-p-min 0.50`) with Single-Dequant `b <= 8` Blackwell Kernels:**  
   Default `p_min=0.00` always submits 15 draft tokens (`b=16` verification), wasting compute on uncertain fresh tokens (`16%–17.5%` acceptance). Setting `--spec-draft-p-min 0.50` dynamically truncates low-confidence drafts at 4–6 tokens — keeping fresh generation inside our fast **single-dequant `b <= 8` `mmvq.cu` Blackwell kernels** (**97.4–100.6 tok/s** fresh Python, **92.9–94.6 tok/s** fresh Turkish, `46.5%–52.2%` acceptance) — while letting high-confidence code edits burst to full 15-token blocks (**333.3–342.1 tok/s**, **92.7%** acceptance). Back-to-back testing proves v1.0 regressed **−7.4%** under DFlash-2 due to its `b=4..8` register cliff, while our single-dequant kernels recover **+9.3% over v1.0** and beat Stock across all three workloads with **100% identical draft acceptance counts**.
3. **Full Long-Context Scaling Profile (`0 → 112K` Filled KV Cache):**  
   Measured directly on RTX 5070 Ti 16 GB (`-fa 1 -ctk f8_e4m3 -ctv f8_e4m3`): Muse Glimmer's 39 sliding-window + 13 global attention layers retain **95.9% speed at 4K** (`63.5 tok/s`), **91.2% at 32K** (`60.4 tok/s`), **82.3% at 64K** (`54.5 tok/s`), and **74.2% at 112K filled context** (`49.1 tok/s`).
4. **All v2.0 Lossless `sm_120a` CUDA Kernel Innovations Retained:**  
   Single-dequant multi-column (`ncols_dst = 2..8`) IQ kernels (`REG: 163 → 100` at `b=4`, `241 → 142` at `b=8`), `rpb=2` hybrid mixed-precision 52/52-layer FFN + dual attention fusion (`ne11 = 1..2`), `IQ3_XXS/IQ3_S/IQ2_XXS` static `__shared__` LUTs (`LDS`), zero-carry 5-op sign negation, single-DP4A `Q3_K`, empirical Shannon entropy proof (`97.25%–99.78%` density), and 11 negative ablations.

---

## Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`, 128K `-np 2`)

### 1. Live Server End-to-End Speed (512-Token Full Generation, 128K `-np 2`, 100% GPU)

| Mode (v3.0 `bin-sm120`, 128K `-np 2`) | Fresh Python Code | Fresh Turkish Prose | Code Editing | Acceptance (`Code / TR / Edit`) | VRAM Used |
| :--- | ---: | ---: | ---: | :--- | ---: |
| No Speculative (`none`) | 68.26 tok/s | 65.49 tok/s | 66.25 tok/s | — | 12.89 GiB |
| v2.0 Default (`ngram-mod`) | 61.84 tok/s | 62.94 tok/s | 115.34 tok/s | `18.8% / 18.8% / 80.3%` | 12.86 GiB |
| DFlash-2 (`n_max=15, p_min=0.00`) | 91.25 tok/s | 85.76 tok/s | 235.31 tok/s | `17.5% / 16.1% / 59.9%` | 15.14 GiB |
| **v3.0 DFlash-2 (`n_max=15, p_min=0.50`)** | **97.43–100.57 tok/s** | **92.88–94.58 tok/s** | **333.28–342.09 tok/s** | **`52.2% / 46.5% / 92.7%`** | **15.11–15.29 GiB** |
| Gain vs. `ngram-mod` | **+58% to +63%** | **+48% to +50%** | **+189% to +197% (3.0×)** | — | +2.3 GiB |

### 2. Kernel Synergy Under DFlash-2 (`n_max=15, p_min=0.50`, Back-to-Back, 512 Tokens)

| CUDA Backend (`ggml-cuda.dll`) | Fresh Python | Fresh Turkish | Code Editing | Draft Acceptance (`Code / TR / Edit`) |
| :--- | ---: | ---: | ---: | :--- |
| Stock Native `sm_120a` | 96.82 tok/s | 91.85 tok/s | 333.94 tok/s | `354/678` · `347/747` · `473/510` |
| Custom v1.0 (unrolled register cliff) | 89.67 tok/s (−7.4%) | 86.88 tok/s (−5.4%) | 338.47 tok/s | `354/678` · `347/747` · `473/510` |
| **Custom v2/v3 (Single-Dequant)** | **98.00 tok/s (+9.3% v1)** | **92.95 tok/s (+7.0% v1)** | **339.90 tok/s (+1.8% Stk)** | **`354/678` · `347/747` · `473/510` (Exact Match)** |

### 3. Single-Token Ceiling, Multi-Token Steady-State (`b = 1..8`), & Zero-Drift Perplexity

| Test (`-ngl 99 -fa on -ctk f8_e4m3 -ctv f8_e4m3`) | Stock CUDA 12.4 (`sm_90`) | Stock Native `sm_120a` | Custom v1.0 | **Custom v2/v3** | Exact Parity (`Stock == v2/v3`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Idle GPU `tg128`** (`llama-bench`) | 61.80 tok/s | 65.40 ± 0.44 | 70.83 ± 0.36 | **70.83 ± 0.36** (**95.2%** ceiling) | — |
| **PPL `b = 1`** (2-chunk steady-state) | — | 63.8 tok/s | 67.7 tok/s | **66.8 tok/s** (+4.7% Stock) | `2.6624 ± 0.34439` (**0.00000**) |
| **PPL `b = 2`** (2-chunk steady-state) | — | 119.6 tok/s | 111.8 tok/s | **122.5 tok/s** (+2.4% Stk / +9.6% v1) | `2.6385 ± 0.34002` (**0.00000**) |
| **PPL `b = 3`** (2-chunk steady-state) | — | 152.4 tok/s | 135.4 tok/s | **165.2 tok/s** (+8.4% Stk / +21.9% v1) | `2.6551 ± 0.34396` (**0.00000**) |
| **PPL `b = 4`** (2-chunk steady-state) | — | 177.8 tok/s | 150.6 tok/s | **188.2 tok/s** (+5.9% Stk / +25.0% v1) | `2.6624 ± 0.34700` (**0.00000**) |
| **PPL `b = 6`** (2-chunk steady-state) | — | 228.6 tok/s | 188.2 tok/s | **230.6 tok/s** (+0.9% Stk / +22.5% v1) | `2.6508 ± 0.34479` (**0.00000**) |
| **PPL `b = 8`** (2-chunk steady-state) | — | 266.7 tok/s | 213.3 tok/s | **281.3 tok/s** (+5.5% Stk / +31.9% v1) | `2.6503 ± 0.34465` (**0.00000**) |
| **PPL `b = 256`** (prefill) | — | 0.21 s | 0.21 s | **0.23 s** | `2.6546 ± 0.34452` (**0.00000**) |
| **Live Concurrent `-np 2`** (`ngram-mod` off) | — | 102.85 tok/s | 91.20 tok/s | **106.91 tok/s** (+17.2% v1) | Dual-slot aggregate |

### 4. Long-Context Decode Scaling (`llama-bench -n 64 -d 0..114688`, FP8 KV, FlashAttention)

| Filled KV Depth (`-d`) | `0` | `4,096` | `16,384` | `32,768` | `65,536` | `114,688` (~112K) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decode (`tg64`)** | **66.19 ± 1.66** | **63.50 ± 1.57** | **61.45 ± 1.45** | **60.35 ± 1.67** | **54.47 ± 1.46** | **49.11 ± 1.91 tok/s** |
| **Speed Retained** | 100.0% | **95.9%** | **92.8%** | **91.2%** | **82.3%** | **74.2%** |

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows `ggml-cuda.dll` (43.3 MB, CUDA 13.0 `sm_120a`, SHA256: `737A8FDA706DF6115750AA032A81EDF2FD09D86938216912FA6DE3E593A20057`) from [GitHub Releases (`v3.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases).

### 2. Download Models (Main + Optional 1.75 GiB DFlash-2 Draft)
```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
  --local-dir models
```

### 3. Launch v3.0 Optimal Server on RTX 5070 Ti 16 GB (128K `-np 2` + DFlash-2 `p_min=0.50`)
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Automatically falls back to zero-VRAM `ngram-mod` if the draft model path does not exist.)*

---

## Verification & Benchmarks

- **Multi-batch perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **v3.0 DFlash-2 + `p_min` benchmark:** `python benchmarks/bench_dflash2.py --server bin-sm120/llama-server.exe --model ... --draft ... --p-min 0.50`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`
- **Read-only GDDR7 roofline:** `nvcc -O3 -arch=sm_120a benchmarks/bench_stream.cu -o bench_stream && ./bench_stream`

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Breaking the 74 tok/s GDDR7 Wall on 16 GB Blackwell: Lossless Single-/Multi-Token IQ/K-Quant CUDA Kernel Fusion, DFlash-2 Dynamic Drafting, and 128K Scaling (v3.0)},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
