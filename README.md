# Blackwell `sm_120a` Lossless Full-Stack LLM Inference for `llama.cpp` (v5.1)

> **100% Tensor Core `mmq-few` weight coverage across `b = 5..32`** (adding `Q2_K`, `Q2_0`, algebraic-folded `IQ1_S`/`IQ1_M`, `IQ4_XS min=5`, and `MMQ_FEW_MAX_NCG=4` breaking **1,010 tok/s** peak at `pp32`), **+3.5% to +20.3%** interleaved verification speedup over v5.0 (`pp12: +20.3%`, `pp16: +17.3%`, `pp28: +19.0%`), **269.6 tok/s** cold unseen Python (**+9.4%** over v5.0, **100% char-identical**), **726.7 tok/s** realistic code editing (**100% char-identical**), **128K–256K unified `-np 2` + Cascade Speculation 100% GPU-resident** on a single **16 GB RTX 5070 Ti** with **long-context FA FP16 overflow & RoPE K-shift fixes** — and **strictly zero quality loss** (`0.0000` 16K PPL parity at `b=32` & `b=256`, **10/10** 60K multi-needle NIAH recall).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/Quality-Zero%20Loss%20%7C%2010%2F10%2060K%20NIAH-brightgreen.svg)](#verification--benchmarks)

📄 **Technical Paper (v5.1 with Native Vector Figures & 17 Empirical Ablations):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v5.1.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases)

---

## What's New in v5.1 (100% Tensor Core `mmq-few`, `b = 25..32`, & Long-Context Safety)

1. **100% `mmq-few` Quantization Coverage (`Q2_K`, `Q2_0`, `IQ1_S`, `IQ1_M` + `IQ4_XS min_ncols=5`) (`ggml/src/ggml-cuda/mmq-few.cu`):**  
   Auditing all 365 tensors of `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` revealed **55 tensors / 1,159.3 MB (11.7% of GPU weights)** remained outside `mmq-few` in v5.0 (`Q2_K`: 23 tensors / 691.1 MB, `Q2_0`: 8 tensors / 180.2 MB, `IQ1_M`: 13 tensors / 146.9 MB, `IQ1_S`: 11 tensors / 141.1 MB). v5.1 adds all four Blackwell INT8 Tensor Core decoders using FP32 `D4` scales:
   - **`IQ1_S` & `IQ1_M` Algebraic Exact Integer Folding:** Exploiting `IQ1S_DELTA == IQ1M_DELTA == 0.125`, `w = (grid - 1) ± 0.125 = (8·grid - (7 or 9)) / 8 ∈ {-9, -7, -1, +1, +7, +9}` is folded directly into 8-bit signed integers via `__vsub4(v << 3, neg ? 0x09090909 : 0x07070707)` with scale `d * 0.125f` — **single INT8 MMA, zero `DS4`, zero `sumy`, zero float delta**.
   - **`Q2_K` & `Q2_0`:** Exact per-16-value `sc`/`m` via `mmq_few_mma_k16` (`Q2_K`) and 4-`PRMT` unpack (`Q2_0`), plus lowering `IQ4_XS` `min_ncols` from `6 → 5` (covering the `714.4 MB` `output.weight` at `b = 5`).
   - Result: **100.0%** of GPU weights run on Blackwell INT8 Tensor Core `mmq-few`, delivering **+3.5% to +20.3%** interleaved `pp5..pp24` speedup over v5.0 (`pp12: +20.3%`, `pp15: +18.1%`, `pp16: +17.3%`, `pp24: +16.4%`) and **sharper** perplexity (`c=512 b=16: 7.4472 → 7.4411`).
2. **`MMQ_FEW_MAX_NCG = 4` (`b = 25..32` Tensor Core Verification) (`ggml/src/ggml-cuda/mmq-few.cu`):**  
   Extends `mmq-few` from 3 to 4 column groups (`b = 25..32`), boosting `pp28` by **+19.0%** (`722.4 → 859.6 tok/s`) and `pp32` by **+16.2%** (`826.5 → 960.4 tok/s`, breaking **1,010.1 tok/s** peak!) with **0.0000** 16K PPL delta (`1.0832 == 1.0832`) and **-8.6%** wall time.
3. **Upstream Long-Context Numerical Safety Fixes (Zero Overhead):**  
   Backported `ggml-org/llama.cpp#36325` (`fattn_limit_KQ_sum` FP16 `VKQ` accumulator overflow guard in `fattn-common.cuh` & `fattn-mma-f16.cuh`, **0.00%** 60K prefill overhead: `1682 vs 1682 tok/s`) and `#36012` (RoPE K-shift magnitude fix in `src/llama-kv-cache.cpp`) for rock-solid 128K–256K sessions.
4. **All v1–v5.0 Innovations Retained + 17 Empirical Negative Ablations:**  
   Includes v5.0's `IQ3_XXS`/`IQ2` `mmq-few`, Multi-Shape CUDA Graph Cache (32-slot LRU), Cascade Speculation (`ngram-mod,draft-dflash2`), v4.0 Native Quantized MMA FlashAttention + Hybrid SWA-F16 KV (`128K–256K -np 2` in 16 GB), v1–v2 95.2% GDDR7 roofline single-token decode (`70.83 tok/s`), and **17 empirically rejected candidates** (adding v5.1's `#16 Q8_1 activation cache` at `~0.1%` live CUDA-graph delta and `#17 DFlash i>0 logit skip` with zero `ncg` savings).

---

## v5.1 Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### 1. Interleaved `llama-bench` Verification Scaling (`v5.0` vs `v5.1`, 2-Round Interleaved Avg)

| Batch Width (`b`) | v5.0 (88.3% `mmq-few`, `ncg≤3`) | **v5.1 (100% `mmq-few`, `ncg≤4`)** | Gain vs v5.0 |
| :--- | ---: | ---: | ---: |
| `pp5` | `222.42 tok/s` | **`230.18 tok/s`** | **+3.49%** |
| `pp6` | `261.87 tok/s` | **`278.68 tok/s`** | **+6.42%** |
| `pp8` | `331.98 tok/s` | **`366.45 tok/s`** | **+10.38%** |
| `pp10` | `363.60 tok/s` | **`430.64 tok/s`** | **+18.44%** |
| `pp12` | `431.99 tok/s` | **`519.84 tok/s`** | **+20.34%** |
| `pp15` | `545.34 tok/s` | **`643.84 tok/s`** | **+18.06%** |
| `pp16` *(DFlash-2 block)* | `584.85 tok/s` | **`686.15 tok/s`** | **+17.32%** |
| `pp20` | `658.48 tok/s` | **`766.56 tok/s`** | **+16.41%** |
| `pp24` | `782.70 tok/s` | **`911.29 tok/s`** *(peak 938.0)* | **+16.43%** |
| `pp28` *(`ncg=4`)* | `722.42 tok/s` | **`859.63 tok/s`** | **+18.99%** |
| `pp32` *(`ncg=4`)* | `826.51 tok/s` | **`960.42 tok/s`** *(peak 1,010.1)* | **+16.20%** |

### 2. Interleaved Live `llama-server` E2E (Cold Uncontaminated Prompts, `q8_0/q8_0 + SWA-F16`, Cascade `ngram-mod+DFlash-2`)

| Workload (`temperature = 0`, `seed = 42`, 2-Round Interleaved Avg) | v5.0 Cascade | **v5.1 Cascade** | Delta vs v5.0 | Quality Verification |
| :--- | ---: | ---: | ---: | :--- |
| **Unseen Fresh Python** (`B-Tree`, 256 tok) | `246.40 tok/s` | **`269.58 tok/s`** | **+9.41%** | **100% char-identical** |
| **Unseen Fresh Turkish** (220 tok) | `68.44 tok/s` | **`71.94 tok/s`** | **+5.12%** | 16K PPL `0.0000` parity |
| **Unseen Realistic Code Edit** (480 tok) | `725.21 tok/s` | **`726.68 tok/s`** | **+0.20%** | **100% char-identical** (`468/468`) |
| **60,289-Token 5-Needle NIAH** (160 tok) | `212.44 tok/s` (`141/177`) | `203.01 tok/s` (`139/187`) | `1682 == 1682` pp | **10/10 exact recall** |

### 3. Strict Zero-Quality-Loss Perplexity Parity (`q8_0/q8_0 + SWA-F16`)

| Context / Batch | v5.0 PPL | **v5.1 PPL** | PPL Delta | Wall Time |
| :--- | ---: | ---: | ---: | ---: |
| `512 × 4` / `b=16` | `7.4472` | **`7.4411`** | **`-0.0061`** *(sharper)* | `8.96s → 8.30s` |
| `512 × 4` / `b=24` | `7.4525` | **`7.4505`** | **`-0.0020`** *(sharper)* | `8.15s → 7.79s` |
| `512 × 4` / `b=32` | `7.4501` | **`7.4497`** | **`-0.0004`** *(sharper)* | `7.94s → 7.57s` |
| **`16K × 2` (32,768 tok) / `b=16`** | `1.0828` | **`1.0830`** | `+0.0002` | **`66.20s → 57.50s` (-13.1%)** |
| **`16K × 2` (32,768 tok) / `b=32`** | `1.0832` | **`1.0832`** | **`+0.0000`** | **`51.45s → 47.00s` (-8.6%)** |
| **`16K × 2` (32,768 tok) / `b=256`** | `1.0830` | **`1.0830`** | **`+0.0000`** | `26.67s vs 26.83s` |

### 4. Production Launcher Smoke Tests (16 GB RTX 5070 Ti, All Layers GPU-Resident)
- **128K `-np 2` (`q8_0/q8_0 + SWA-F16`):** `6.1s` cold boot, `15,016 / 16,303 MiB` VRAM, **`268.51 tok/s`** (`115/145` accepted)
- **256K `-np 2` (`q4_0/q4_0 + SWA-F16`):** `6.1s` cold boot, `15,104 / 16,303 MiB` VRAM, **`282.66 tok/s`** (`115/149` accepted)

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows v5.1.0 drop-in DLLs from [GitHub Releases (`v5.1.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases):
- `ggml-cuda.dll` (48.43 MB, CUDA 13.0 `sm_120a`, SHA256: `890A2A64C36A17AD3495753FA162F655FEF97888E635923B98235AC55961BDAD`)
- `llama.dll` (3.66 MB, Hybrid `LLAMA_KV_SWA_F16=1` + `#36012` RoPE K-shift fix, SHA256: `8389EE6CE794F26C7EEF32E3C5D03774E85B5D79BD413B8F95F9FB3D89CB68CB`)

### 2. Launch v5.1 Optimal Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Sets `LLAMA_KV_SWA_F16=1` and launches 128K `-np 2` `q8_0/q8_0` + Cascade `ngram-mod,draft-dflash2`; swap `-c 262144 -ctk q4_0 -ctv q4_0` for 256K mode or `-c 196608 -ctk q8_0 -ctv q4_0` for 192K mode.)*

---

## Verification & Benchmarks

- **v5.1 Interleaved `llama-bench` (`pp5..pp32`) & 16K PPL Parity:** `python benchmarks/bench_v51.py --base-bin ... --new-bin ... --model ... --corpus paper/paper.tex`
- **v5.0 Tensor Core `mmq-few`, Multi-Shape CUDA Graph, & Cascade NIAH:** `python benchmarks/bench_v5.py --bin-dir bin-sm120 --model ... --draft ...`
- **v4.0 KV Cache 16K PPL, 0/64K/112K scaling, & 47K NIAH:** `python benchmarks/bench_kv_v4.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex --swa-f16`
- **Multi-batch weight perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Full-Stack 16 GB Blackwell LLM Inference (v5.1): 100\% Tensor Core mmq-few (b=5..32), Lossless IQ/K-Quant Fusion, Multi-Shape CUDA Graphs, Quantized MMA FlashAttention, and Cascade Speculation},
  author = {Batuhan Erenler},
  year   = {2026},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
