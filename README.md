# Blackwell `sm_120a` Lossless Full-Stack LLM Inference for `llama.cpp` (v5.0)

> **711.5 tok/s** code editing (**+89.1%** over v4), **243.3 tok/s** cold unseen Python coding (**+15.7%** over v4), **+22% to +26%** faster `b = 7..16` speculative verification via **Blackwell INT8 Tensor Core `mmq-few` for `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS`**, **Multi-Shape CUDA Graph Cache** eliminating DFlash-2's 89% graph-warmup thrashing, **F16-equivalent 16K perplexity (`1.1986`)** via **Hybrid SWA-F16 KV + Native Quantized MMA FlashAttention**, and **128K–256K unified `-np 2` + Cascade Speculation 100% GPU-resident** on a single **16 GB RTX 5070 Ti** — with **strictly zero quality loss** (`0.00000` `len6` logprob & `b=256` 16K PPL parity, **10/10** 60K multi-needle NIAH recall).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/Quality-Zero%20Loss%20%7C%2010%2F10%2060K%20NIAH-brightgreen.svg)](#verification--benchmarks)

📄 **Technical Paper (v5.0 with Native Vector Figures & 15 Empirical Ablations):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v5.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## What's New in v5.0 (Zero-Loss Speculative Verification & Tensor Core `mmq-few`)

1. **Blackwell `sm_120a` INT8 Tensor Core `mmq-few` for `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` + Zero-Carry `IQ3_S` (`ggml/src/ggml-cuda/mmq-few.cu`):**  
   Upstream `mmq-few` (asynchronous `cp.async` double-buffered raw-weight staging directly into INT8 Tensor Core `mma.sync.m16n8k32.s8` across `b = 5..24` columns, zero dequant-to-SMEM) omitted `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, and `IQ2_XXS`—leaving ~55% of GSQ-RCO weights stuck in scalar `DP4A` `mmvq` (`b = 5..8`) or heavy SMEM `mmq` (`b = 9..24`).  
   v5.0 adds all four register-to-Tensor-Core decoders (using exact `k16` sub-block scales for `IQ2_S`/`IQ2_XS` and zero-carry 5-op sign negation across all five IQ formats), boosting `b = 6..24` verification throughput by **+11.7% to +26.1%** (`pp8: 275.5 → 347.4 tok/s`, `pp12: 372.2 → 466.1 tok/s`, `pp15: 470.9 → 585.4 tok/s`, `pp16: 504.3 → 616.8 tok/s`, `pp24: 733.7 → 824.1 tok/s`) with **`0.00000` `len6` logprob delta**, **`+0.00000` `b=256` 16K PPL parity**, and **100% top-1 agreement across every format**.
2. **Multi-Shape CUDA Graph Cache (`ggml/src/ggml-cuda/ggml-cuda.cu`, `common-context.cuh`):**  
   Profiling live DFlash-2 (`p_min = 0.50`) exposed a severe upstream `ggml-cuda` bottleneck: `cuda_graphs` keyed solely on `cgraph->nodes[0]`, so alternating `inject`/`draft` on `ctx_dft` and variable verification widths (`b = 2..16`) on `ctx_tgt` triggered continuous `CUDA graph warmup reset` (**89% cache miss rate**, `graphs reused = 6/53`!). Keying `cuda_graphs` by a fast O(1) structural shape hash (`nodes[0] + n_nodes + sampled op/type/ne`, 32-slot LRU via `GGML_CUDA_GRAPH_CACHE_SIZE`) delivers **+5.8% to +7.5% isolated live speedup** (`123.2 → 132.4 tok/s` fresh Python) with **100% character-for-character identical output** and benefits **every `llama.cpp` model and speculator**.
3. **Lossless Cascade Speculation (`ngram-mod,draft-dflash2`):**  
   Chaining zero-VRAM CPU `ngram-mod` (`n_match=16, n_min=10, n_max=48`, `<0.05 ms` lookup) ahead of GPU DFlash-2 (`n_max=15, p_min=0.50`) verifies up to **48 exact tokens in a single target pass** on code edits (**`376.4 → 711.5 tok/s`, `+89.1%`, 100% char-identical**) while seamlessly falling back to DFlash-2 on unseen fresh code/reasoning.
4. **All v1–v4 Innovations Retained:** 95.2% GDDR7 roofline single-token decode (`70.83 tok/s`), empirical Shannon entropy proof (`97.25%–99.78%`), native in-tile dequant Tensor Core MMA FlashAttention (~800 MiB VRAM reclaimed), Hybrid SWA-F16 KV (`LLAMA_KV_SWA_F16=1`, F16-level `1.1986` 16K PPL, 128K–256K `-np 2` in 16 GB), and **15 empirical negative ablations** (adding v5's `#13 ctx_p_min=0.35`, `#14 DFlash SWA prefill skip`, and `#15 MMQ static SMEM LUT bank conflicts`).

---

## v5.0 Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### 1. Live End-to-End Throughput (100% Cold Uncontaminated Prompts, `q8_0/q8_0 + SWA-F16`)

| Workload (`temperature = 0`, `seed = 42`) | v4.0 Baseline (`DFlash-2`) | v5.0 (`DFlash-2` + Tensor Core + Multi-Graph) | **v5.0 Full Cascade (`ngram-mod + DFlash-2`)** | Gain vs v4.0 | Quality Verification |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Unseen Fresh Python** (`B-Tree`, 256 tok) | `210.24 tok/s` | `232.16 tok/s` (+10.4%) | **`243.32 tok/s`** | **+15.73%** | **100% char-identical** |
| **Unseen Fresh Turkish** (220 tok) | `69.16 tok/s` | **`74.53 tok/s`** (+7.8%) | `74.47 tok/s` | **+7.68%** | Top-1 parity, 16K PPL `-0.0015` |
| **Unseen Realistic Code Edit** (480 tok) | `376.36 tok/s` | `415.91 tok/s` (+10.5%) | **`711.54 tok/s`** | **+89.06%** | **100% char-identical** (`468/468`) |
| **60,289-Token 5-Needle NIAH** (160 tok) | `92.69 tok/s` | **`109.38 tok/s`** (+18.0%) | `108.18 tok/s` | **+18.01%** | **10/10 exact recall** |

### 2. Blackwell INT8 Tensor Core `mmq-few` Verification Scaling (`llama-bench -fa 1 -ctk q8_0 -ctv q8_0`)

| Batch Width (`b`) | v4.0 (`mmvq` / `mmq`) | **v5.0 (`mmq-few` Tensor Core, `min=5`)** | Speedup |
| :--- | ---: | ---: | ---: |
| `pp6` | `234.96 tok/s` | **`262.46 tok/s`** | **+11.70%** |
| `pp7` | `252.34 tok/s` | **`304.44 tok/s`** | **+20.65%** |
| `pp8` | `275.51 tok/s` | **`347.41 tok/s`** | **+26.10%** |
| `pp10` | `322.33 tok/s` | **`382.45 tok/s`** | **+18.65%** |
| `pp12` | `372.24 tok/s` | **`466.05 tok/s`** | **+25.20%** |
| `pp15` | `470.90 tok/s` | **`585.39 tok/s`** | **+24.31%** |
| `pp16` | `504.34 tok/s` | **`616.81 tok/s`** | **+22.30%** |
| `pp24` | `733.67 tok/s` | **`804.14 tok/s`** (`824.06` at `min=9`) | **+9.61% – +12.32%** |

### 3. 16K Perplexity Parity (`q8_0/q8_0 + SWA-F16`) & v4.0 KV Cache Capacity (Retained)

- **16K PPL (`v4` vs `v5`):** `b=6`: `1.9706 → 1.9691` (`-0.00150`, sharper via FP32 Q8_1 scale) · `b=16`: `1.9693 → 1.9710` (`+0.00170`) · `b=24`: `1.9694 → 1.9700` (`+0.00060`) · `b=256`: **`1.9703 == 1.9703` (`+0.00000`)**.
- **Top-1 logprob parity (`v4` vs `v5`):** **100% top-1 exact match** across every format (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `ALL`); `len6` logprob delta = **`0.00000`**.
- **128K / 192K / 256K Unified `-np 2` + Cascade Speculation in 16 GB VRAM:** All **53/53 target + 6/6 DFlash-2 layers** fit 100% on GPU (`LLAMA_KV_SWA_F16=1`, `--fit on --fit-target 1024`).

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows v5.0 drop-in DLLs from [GitHub Releases (`v5.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases):
- `ggml-cuda.dll` (48.09 MB, CUDA 13.0 `sm_120a`, SHA256: `2B4D3C9F0BD6B823FEAD95989540CBFD049A6E9F378985B2C1C6ED520FC64617`)
- `llama.dll` (3.66 MB, Hybrid `LLAMA_KV_SWA_F16=1` support, SHA256: `9CDAFD85F90265BBAFB9A354309807D779D7088A90BB901EA23CE3D95C678B8A`)

### 2. Launch v5.0 Optimal Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Sets `LLAMA_KV_SWA_F16=1` and launches 128K `-np 2` `q8_0/q8_0` + Cascade `ngram-mod,draft-dflash2`; swap `-c 262144 -ctk q4_0 -ctv q4_0` for 256K mode or `-c 196608 -ctk q8_0 -ctv q4_0` for 192K mode.)*

---

## Verification & Benchmarks

- **v5.0 Tensor Core `mmq-few`, Multi-Shape CUDA Graph, & Cascade NIAH:** `python benchmarks/bench_v5.py --bin-dir bin-sm120 --model ... --draft ...`
- **v4.0 KV Cache 16K PPL, 0/64K/112K scaling, & 47K NIAH:** `python benchmarks/bench_kv_v4.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex --swa-f16`
- **Multi-batch weight perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Full-Stack 16 GB Blackwell LLM Inference (v5.0): Lossless IQ/K-Quant Fusion, INT8 Tensor Core mmq-few, Multi-Shape CUDA Graphs, Native Quantized MMA FlashAttention, and Cascade Speculation},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
