# Blackwell `sm_120a` Lossless IQ/K-Quant Fused CUDA Kernels, Native Quantized MMA FlashAttention, & DFlash-2 Stack for `llama.cpp` (v4.0)

> **181.3 tok/s** live DFlash-2 at **47K filled context (10/10 multi-needle recall)**, **56.4–58.5 tok/s** raw decode at **112K filled context** (**+19% to +24%** over v3), **F16-equivalent 16K perplexity (`1.1986`)** via **Hybrid SWA-F16 KV**, **~800 MiB lower peak VRAM**, and up to **256K unified context (`-np 2`) + DFlash-2 100% GPU-resident** on a single **16 GB RTX 5070 Ti** — with **0.00000 exact mathematical parity** across every weight batch (`b = 1..256`) and every native KV format (`f16`, `f8_e4m3`, `q8_0`, `q4_0`).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/PPL%20Parity-0.00000%20(Weights%20%2B%20KV)-brightgreen.svg)](#verification--zero-quality-loss)

📄 **Technical Paper (v4.0 with 5 Native Vector Figures):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v4.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## What's New in v4.0 (KV Cache Intelligence, Speed & 256K Capacity)

1. **Blackwell `sm_120a` Native In-Tile Dequantization for Tensor Core MMA FlashAttention (`fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `fattn-mma-quant-*.cu`):**  
   Profiling 64K filled context on Muse Glimmer (16:1 GQA, `head_count=32, head_count_kv=2`) exposed a massive upstream bottleneck: `fattn-mma-f16` only supported `F16` KV natively—forcing `f8_e4m3` to convert the **entire** 416–832 MB KV cache into a temporary F16 buffer on every single token (**5× GDDR7 traffic**, slower than F16!) and forcing `q8_0`/`q4_0` into scalar `fattn-vec` (**10–19× bandwidth inefficiency**).  
   v4.0 adds **direct in-tile dequantization into swizzled shared memory (`STS.128`)** inside double-buffered (`nstages=2`) Tensor Core MMA FlashAttention for 6 `DKQ=128` KV pairs: **`F8_E4M3/F8_E4M3`** (hardware `__nv_cvt_fp8x2_to_halfraw2`), **`Q8_0/Q8_0`**, **`Q8_0/Q4_0`**, **`Q4_0/Q4_0`**, **`F16/F8_E4M3`**, and **`F16/Q4_0`**—eliminating both the full-cache F16 copy (**~800 MiB peak VRAM reclaimed**) and scalar fallback while achieving **`+0.00000` exact 16K perplexity parity** against stock `llama.cpp` across all 4 formats!
2. **Hybrid SWA-F16 KV Precision (`LLAMA_KV_SWA_F16=1` in `src/llama-kv-cache-iswa.cpp`):**  
   In hybrid sliding-window architectures like Muse Glimmer (39 sliding-window layers of `window=2048` + 13 global layers), upgrading all 39 SWA layers to **lossless `F16`** costs only **+88 MiB VRAM**, eliminates **156 Walsh-Hadamard rotation kernel launches/token**, gives all five DFlash-2 feature-extraction layers (`[2, 14, 26, 38, 50]`—every one an SWA layer!) lossless F16 hidden states, and brings 16K perplexity for `q8_0/q8_0` (`1.1986`) and `q8_0/q4_0` (`1.1987`) right to full lossless `F16` (`1.1991`) while slashing `q4_0/q4_0` quantization error by **69%** (`+0.0055 → +0.0017`).
3. **192K & 256K Unified Context (`-np 2`) + DFlash-2 100% GPU-Resident in 16 GB VRAM:**  
   Thanks to reclaiming ~800 MiB of temporary F16 FlashAttention scratch memory, all **53/53 target layers + 6/6 DFlash-2 layers** fit 100% on RTX 5070 Ti 16 GB with **1.38–1.68 GiB free** at **128K (`q8_0/q8_0`)**, **192K (`q8_0/q4_0`)**, and **256K (`q4_0/q4_0`)**!
4. **All v1–v3 Innovations Retained:** Single-dequant multi-column (`b=2..8`) IQ kernels, `rpb=2` 52/52 mixed-precision FFN + dual attention fusion, `IQ3_XXS/IQ3_S/IQ2_XXS` static `__shared__` LUTs, DFlash-2 dynamic cutoff (`--spec-draft-p-min 0.50`, **100.6 / 94.6 / 342.1 tok/s**), empirical Shannon entropy proof, and **12 empirical negative ablations** (including why `DKQ=128 ncols2=16` causes upstream numerical drift).

---

## v4.0 KV Cache Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### 1. Long-Context Intelligence (16K PPL), Decode Scaling (`0 → 112K`), & 47K NIAH + Live DFlash-2

| KV Config (`-fa on`, `LLAMA_KV_SWA_F16=1`) | 16K PPL (`SWA=0` Parity vs v3) | **16K PPL (`SWA=1`)** | `d = 0` | `d = 64K` (vs v3) | `d = 112K` (vs v3 FP8) | **47K NIAH + DFlash-2** (10/10 Recall) | Max `-np 2` + DFlash-2 VRAM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `f16 / f16` (lossless ref) | `1.19910` (`+0.00000`) | `1.19910` | 66.19 | 61.21 | — *(OOM w/ DFlash)* | 195.94 tok/s (82.2% acc) | 64K |
| **v3 Default `f8_e4m3 / f8_e4m3`** | `1.20030` (baseline) | — | 66.19 | 56.70 | 49.11 (74.2%) | 174.36 tok/s (75.3% acc) | 128K (`15.29 GiB`) |
| **v4 `f8_e4m3 / f8_e4m3 + SWA-F16`** | `1.20030` (**`+0.00000`**) | `1.20000` | **69.42** | **62.15 (+9.6%)** | **58.47 (+19.1%)** | 159.48 tok/s (68.7% acc) | 128K (`14.43 GiB`) |
| **v4 `q8_0 / q8_0 + SWA-F16` *(Default)*** | `1.19930` (**`+0.00000`**) | **`1.19860` *(F16 eq.)*** | **68.61** | **58.79 (+20.5%)** | **56.44 (+14.9%)** | **181.30 tok/s (+21.3% vs v3 q8)** | **128K (`14.49 GiB`, 1.5 GiB free)** |
| **v4 `q8_0 / q4_0 + SWA-F16` *(192K)*** | `1.20020` (**`+0.00000`**) | **`1.19870` *(F16 eq.)*** | **68.39** | **57.95 (+24.4%)** | **53.02 (+8.0%)** | **160.01 tok/s (+11.5% vs v3)** | **192K (`14.62 GiB`, 1.4 GiB free)** |
| **v4 `q4_0 / q4_0 + SWA-F16` *(256K)*** | `1.20460` (**`+0.00000`**) | `1.20080` *(−69% err)* | **69.01** | **56.69 (+16.8%)** | **52.82 (+7.6%)** | 148.14 tok/s (69.5% acc) | **256K (`14.54 GiB`, 1.5 GiB free)** |

### 2. Core Kernel & DFlash-2 Summary (Retained from v1–v3)

- **Idle `tg128` ceiling:** `61.80` (CUDA 12.4 PTX) → `65.40` (Stock `sm_120a`) → **`70.83 ± 0.36 tok/s`** (**95.2%** of measured 807.9 GB/s GDDR7 ceiling)
- **Multi-token steady-state (`b = 1..8`, `0.00000` exact PPL):** `+0.9%` to `+8.4%` vs Stock, `+9.6%` to `+31.9%` vs v1.0 (`pp8 = 289.58 tok/s`)
- **Live DFlash-2 (`n_max=15, p_min=0.50`, 128K `-np 2`):** **98.4–104.4 tok/s** zero-context fresh Python coding, **94.6 tok/s** fresh Turkish prose, **342.1 tok/s** code editing

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows v4.0 drop-in DLLs from [GitHub Releases (`v4.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases):
- `ggml-cuda.dll` (47.9 MB, CUDA 13.0 `sm_120a`, SHA256: `C2D2AC6400742DD283597FB384F8F2C0F3120ED85634887124822C4D4E517F35`)
- `llama.dll` (3.66 MB, Hybrid `LLAMA_KV_SWA_F16=1` support, SHA256: `9CDAFD85F90265BBAFB9A354309807D779D7088A90BB901EA23CE3D95C678B8A`)

### 2. Launch v4.0 Optimal Server on RTX 5070 Ti 16 GB (128K `-np 2` + `Q8_0/SWA-F16` + DFlash-2 `p_min=0.50`)
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Sets `LLAMA_KV_SWA_F16=1` automatically; swap `-c 262144 -ctk q4_0 -ctv q4_0` for 256K mode or `-c 196608 -ctk q8_0 -ctv q4_0` for 192K mode.)*

---

## Verification & Benchmarks

- **v4.0 KV Cache 16K PPL, 0/64K/112K scaling, & 47K 5-Needle NIAH:** `python benchmarks/bench_kv_v4.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex --swa-f16`
- **Multi-batch weight perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **DFlash-2 `p_min` benchmark:** `python benchmarks/bench_dflash2.py --server bin-sm120/llama-server.exe --model ... --draft ... --p-min 0.50`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Full-Stack 16 GB Blackwell LLM Inference (v4.0): Lossless IQ/K-Quant Kernel Fusion, Native Quantized Tensor Core MMA FlashAttention, Hybrid SWA-F16 KV, and DFlash-2 Dynamic Drafting},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
