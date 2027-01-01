# Blackwell `sm_120a` Lossless Full-Stack LLM Inference for `llama.cpp` (v5.2)

> **57/57 Fused `gate + up + SwiGLU` Blackwell INT8 Tensor Core `mmq-few` (`ncg=2`, `b=9..16`)**, **tile-aligned Cascade Speculation (`--spec-ngram-mod-n-max 63`, bypassing the `b=49` MMQ tile cliff)**, and **upstream `#36248` speculative yield-worker fix** — delivering **+12.38%** realistic code-editing speedup over v5.1 (**`786.5 tok/s`**, cold peak **`877.2 tok/s`**), **+7.47%** 60K long-context NIAH decode (**`200.7 tok/s`**, cold peak **`229.5 tok/s`**, **10/10 exact recall**), **+7.24%** isolated `pp16` verification (**`712.0 tok/s`**, peak **`758.4 tok/s`**), up to **`291.1 tok/s`** cold fresh Python, **128K–256K unified `-np 2` + Cascade Speculation + Vision (`mmproj`)** 100% GPU-resident on a single **16 GB RTX 5070 Ti** — with **strictly zero quality loss** (**`0.000000`** PPL diff at `c=512 ub=16` & `c=16K` 32,768 tokens, **4/4 `eq=True` char-identical** live outputs).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/Quality-Zero%20Loss%20%7C%204%2F4%20Char--Identical%20%7C%2010%2F10%2060K%20NIAH-brightgreen.svg)](#verification--benchmarks)

📄 **Technical Paper (v5.2 with Native Vector Figures & 21 Empirical Ablations):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v5.2.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases/tag/v5.2.0)  
🔀 **Upstream `llama.cpp` Contribution:** [ggml-org/llama.cpp#36331](https://github.com/ggml-org/llama.cpp/pull/36331)

---

## What's New in v5.2 (57/57 Fused FFN `mmq-few`, Tile-Aligned `ngram63`, & Speculative Yield-Fix)

1. **57/57 Mixed- & Same-Type Fused `gate + up + SwiGLU` inside `mmq-few` (`ncg=2`, `b = 9..16`) (`mmq-few.cu`, `mmq-few.cuh`, `fusion.cu`):**  
   - **100% Inlined Interleaved K-Loop (`nmt=1` up + `nmt=1` gate):** Holds `sum_up[2][4] + sum_gate[2][4]` = 16 floats and `yf[2]` = 16 `int4` — **identical register & SMEM footprint** to unfused `nmt=2` `mmq-few`, while loading quantized `src1_q` into registers **once** for both projections, cutting `quantize_mmq_few_q8_1_cuda` launches in half, and eliminating all `GGML_OP_GLU` launches + ~150 MB/pass intermediate FFN DRAM traffic.
   - **37 Canonical Pairs (`type_a <= type_b` + `a_is_gate`):** Covers **52/52** Muse-Glimmer mixed/same-type `D4` FFN layers, **5/5** DFlash-2 `Q4_K` (`DS4`) FFN layers, and **all 17** standard same-type integer quant formats (`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_*`, `IQ2_*`, `IQ3_*`, `IQ4_*`, `MXFP4`, `Q2_0`).
   - **Strictly gated to `ncg == 2` (`b = 9..16`):** Matches unfused `nunits_stage = 1` for **exact `0.000000` bit-identical PPL**, delivering **+7.24%** isolated `pp16` (`663.94 → 711.98 tok/s`, peak **`758.4 tok/s`**), **+4.38%** live `FRESH_PY` (`264.4 → 276.0`), and **+2.92%** live `NIAH_60K` (`204.7 → 210.6`) with zero regression at `ncg ∈ {1, 3, 4}`. (Runtime toggle: `GGML_CUDA_MMQ_FEW_FUSION=0/1`.)
2. **Tile-Aligned Cascade Speculation (`--spec-ngram-mod-n-max 48 → 63`) (`scripts/start-muse-5070ti.bat`):**  
   Profiling the `llama-bench` batch curve exposed a **-13.8% MMQ tile cliff** right at `b = 49` (`n_max=48` + 1 anchor token: `pp48 = 1,137.5 → pp49 = 980.9 tok/s`), followed by **`pp64 = 1,263.9 tok/s` (+28.9%)**. Setting `--spec-ngram-mod-n-max 63` aligns max `ngram-mod` verification exactly to `b = 64`, accelerating realistic code edits by **+12.38%** and 60K NIAH by **+3.8%–+7.5%** with **100% char-identical output**.
3. **Upstream `#36248` Speculative Yield-Worker Fix (`tools/server/server-queue.cpp`, `server-queue.h`):**  
   Eliminates 3 unnecessary worker-thread wake/wait stalls per speculative decoding round in `llama-server` when the task queue is empty (peak cold `FRESH_PY` reaches **`291.11 tok/s`**, peak 60K NIAH reaches **`229.50 tok/s`**).
4. **All v1–v5.1 Innovations Retained + 21 Empirical Negative Ablations:**  
   Includes v5.1's 100% Tensor Core `mmq-few` (`b=5..32`, `Q2_K`/`Q2_0`/algebraic-folded `IQ1_S`/`IQ1_M`, `ncg=4` peak **1,010.1 tok/s**), `#36325` FA FP16 overflow guard & `#36012` RoPE K-shift fix, v5.0 Multi-Shape CUDA Graph Cache (32-slot LRU), v4.0 Native Quantized MMA FlashAttention + Hybrid SWA-F16 KV (`128K–256K -np 2` in 16 GB), v1–v2 95.2% GDDR7 roofline decode (`70.83 tok/s`), and **21 empirically rejected candidates** (adding v5.2's `#18 --backend-sampling` at `-6.80%` 60K NIAH, `#19 fused dflash2_conv` at `-8.51%` `FRESH_PY`, `#20 min_ncols=4` at `-6.58%` `FRESH_TR` + `eq=False`, and `#21 p_min=0.45/0.55` at `-6%..-12%`).

---

## v5.2 Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### 1. Stock (CUDA 12.4) → v5.2.0 End-to-End Progression

| Workload | Stock (CUDA 12.4) | v5.1.0 | **v5.2.0** | Total Gain / Quality |
| :--- | ---: | ---: | ---: | :--- |
| Cold startup | ~90 s *(PTX JIT)* | `6.1 s` | **`6.1–7.0 s`** | **~13–15× faster** |
| Raw single-token (`tg128` idle) | `61.8 tok/s` | `70.8 tok/s` | **`70.8 tok/s`** | **95.2%** of measured GDDR7 ceiling |
| Spec verification (`pp16` / `pp32`) | `504` / — tok/s | `686` / `960` tok/s | **`712.0`** *(peak `758.4`)* / **`960.4`** *(peak `1,010.1`)* | **+41%** on `pp16`, 57/57 fused FFN |
| Fresh Python (`B-Tree`, 256 tok) | `~58 tok/s` | `257.5–269.6 tok/s` | **`257.8–291.1 tok/s`** | **~4.5–5.0×** *(100% char-identical)* |
| Realistic code edit (480 tok) | `~60 tok/s` | `699.8–726.7 tok/s` | **`786.5 tok/s`** *(cold peak `877.2`)* | **~13–14×** *(100% char-identical)* |
| 60,289-tok 5-Needle NIAH (160 tok) | `~48 tok/s` | `186.7–204.8 tok/s` | **`200.7 tok/s`** *(cold peak `229.5`)* | **~4.2–4.8×**, **10/10 exact recall** |
| Max GPU context (`-np 2` + spec + vision) | 128K *(tight)* | 128K (`q8_0`) / 256K (`q4_0`) | **128K (`14.37 GiB`) / 256K (`14.40 GiB`)** | **2× context**, F16-level 16K PPL (`1.1986`) |

### 2. Interleaved 2-Round ABBA Verification (`v5.1` vs `v5.2`, `q8_0/q8_0 + SWA-F16`, `temp=0, seed=42`)

| Cold Unseen Workload | v5.1 (`n_max=48`) | **v5.2 (`57/57 fused + #36248 + n_max=63`)** | Delta vs v5.1 | Quality Verification |
| :--- | ---: | ---: | ---: | :--- |
| **Fresh Python** (`B-Tree`, 256 tok) | `257.46 tok/s` | **`257.81 tok/s`** *(cold peak `291.11`)* | **+0.13%** *(ABCCBA isolated +4.38%)* | **`eq=True`** (`224/308 == 224/308`) |
| **Fresh Turkish** (220 tok) | `69.19 tok/s` | **`69.39 tok/s`** *(peak `70.71`)* | **+0.29%** | **`eq=True`** (`88/178 == 88/178`) |
| **Realistic Code Edit** (480 tok) | `699.81 tok/s` | **`786.48 tok/s`** *(cold peak `877.21`)* | **+12.38%** | **`eq=True`** (100% char-identical) |
| **60,289-Token 5-Needle NIAH** (160 tok) | `186.74 tok/s` | **`200.68 tok/s`** *(cold peak `229.50`)* | **+7.47%** | **`eq=True`**, **10/10 exact recall** |

### 3. Strict Zero-Quality-Loss Perplexity Parity (`v5.1` vs `v5.2`)

| Context / Batch | v5.1 PPL | **v5.2 PPL** | PPL Delta |
| :--- | ---: | ---: | ---: |
| `c=512 × 4` / `ub=12` *(52/52 fused)* | `7.443100` | **`7.443100`** | **`0.000000`** |
| `c=512 × 4` / `ub=16` *(52/52 fused)* | `7.444500` | **`7.444500`** | **`0.000000`** |
| **`c=16K × 2` (32,768 tok, `q8_0/SWA-F16`)** | `1.083100` | **`1.083100`** | **`0.000000`** |

### 4. Production Launcher Smoke Tests (16 GB RTX 5070 Ti, All Layers GPU-Resident + CPU Vision `mmproj`)
- **128K `-np 2` (`q8_0/q8_0 + SWA-F16 + mmproj`):** `14,367 / 16,303 MiB` VRAM, HTTP 200 vision + DFlash-2/ngram63 PASS
- **256K `-np 2` (`q4_0/q4_0 + SWA-F16 + mmproj`):** `7.0 s` boot, `14,403 / 16,303 MiB` VRAM, DFlash-2/ngram63 PASS

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows **v5.2.0** drop-in binaries from [GitHub Releases (`v5.2.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases/tag/v5.2.0):
- `ggml-cuda.dll` (48.98 MB, CUDA 13.0 `sm_120a`, 57/57 fused `mmq-few`, SHA256: `744258981423AFCAEF0DD844F430F5C34A8F213FBE7495D6DAD6B11CDA4CEC05`)
- `llama-server-impl.dll` (4.70 MB, upstream `#36248` yield-worker fix, SHA256: `1DDC1BC04ACAD153C29997DC0CEE6D9260886C9B653467AFD91E522F2FC39F6A`)
- `llama-server.exe` (11 KB, SHA256: `345BFE0E8C80C4769A1C68A79122F32C35352E7D2E5EF603F7AF1528288994F7`)
- `llama.dll` (3.66 MB, Hybrid `LLAMA_KV_SWA_F16=1` + `#36012` RoPE K-shift fix, SHA256: `8389EE6CE794F26C7EEF32E3C5D03774E85B5D79BD413B8F95F9FB3D89CB68CB`)

### 2. Launch v5.2 Optimal Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Sets `LLAMA_KV_SWA_F16=1` and launches 128K `-np 2` `q8_0/q8_0` + Cascade `ngram-mod(n_max=63),draft-dflash2`; swap `-c 262144 -ctk q4_0 -ctv q4_0` for 256K mode or add `--mmproj models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --no-mmproj-offload` for 0-VRAM vision support.)*

---

## Verification & Benchmarks

- **v5.2 Interleaved ABBA Fused `mmq-few` (`pp4..pp32`), PPL Parity, & Live E2E:** `python benchmarks/bench_v52.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex`
- **v5.1 Interleaved `llama-bench` (`pp5..pp32`) & 16K PPL Parity:** `python benchmarks/bench_v51.py --base-bin ... --new-bin ... --model ... --corpus paper/paper.tex`
- **v5.0 Tensor Core `mmq-few`, Multi-Shape CUDA Graph, & Cascade NIAH:** `python benchmarks/bench_v5.py --bin-dir bin-sm120 --model ... --draft ...`
- **v4.0 KV Cache 16K PPL, 0/64K/112K scaling, & 47K NIAH:** `python benchmarks/bench_kv_v4.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex --swa-f16`
- **Multi-batch weight perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`

---

## Citation

```bibtex
@misc{erenler2026blackwelliq,
  title  = {Full-Stack 16 GB Blackwell LLM Inference (v5.2): 57/57 Fused Tensor Core mmq-few, Multi-Shape CUDA Graphs, Quantized MMA FlashAttention, and Tile-Aligned Cascade Speculation},
  author = {Batuhan Erenler},
  year   = {2027},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
