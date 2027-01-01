# Blackwell `sm_120a` Lossless Full-Stack LLM Inference for `llama.cpp` (v6.0)

> **Bit-Exact FP16-Zero `V-Skip` FlashAttention (`Exact-BB-FA`)**, **IEEE-754 FP16 Magic-Bias `Q8_0`/`Q4_0` Dequant (`0x6400`, zero `I2F`/`F2F`)**, **Native `GQA=16` (`ncols2=16`, `DKQ=128`)**, **MMA-Only `Tile-Spec {0,1,2,3,7,15}`**, **Exact Bellman 1D Viterbi Expected-Length DP**, and **600 s CUDA Graph TTL** — delivering **+17.04%** raw 120K `q4_0` decode (**`61.53 tok/s`**, cutting FlashAttention latency by **-56.3%**!), **+10.84%** raw 120K `q8_0` decode (**`60.64 tok/s`**), **+16.45%** live 60K 5-Needle NIAH (**`253.77 tok/s`**, peak **`258.28 tok/s`**, **10/10 exact recall**), **+10.73%** live 112K 5-Needle NIAH (**`125.01 tok/s`**, peak **`125.98 tok/s`**, **10/10 exact recall**), **+7.64%** Turkish (**`81.61 tok/s`**), and **+2.50%** code editing (**`874.05 tok/s`**, peak **`879.50 tok/s`**) on a single **16 GB RTX 5070 Ti** — with **strictly zero quality loss** (**`+0.000000`** bit-exact 16K PPL parity on both `q8_0` and `q4_0`).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__120a-76B900.svg)](#quick-start)
[![Verification](https://img.shields.io/badge/Quality-Zero%20Loss%20%7C%20+0.000000%2016K%20PPL%20%7C%2010%2F10%20112K%20NIAH-brightgreen.svg)](#verification--benchmarks)

📄 **Technical Paper (v6.0 with Native Vector Figures & 23 Empirical Ablations):** **[Read PDF (`paper/paper.pdf`)](paper/paper.pdf)** · [Markdown (`paper/paper.md`)](paper/paper.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex)  
📦 **Prebuilt Windows Release (RTX 50xx / CUDA 13.0):** [GitHub Releases (`v6.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases/tag/v6.0.0)  
🔀 **Upstream `llama.cpp` Contribution:** [ggml-org/llama.cpp#36331](https://github.com/ggml-org/llama.cpp/pull/36331)

---

## What's New in v6.0 (Five Mathematically Lossless Inventions)

1. **Bit-Exact FP16-Zero V-Tile Pruning (`Exact-BB-FA`) inside Quantized MMA FlashAttention (`fattn-mma-f16.cuh`):**  
   In Tensor Core MMA FlashAttention, softmax weights `KQ_C` are converted to FP16 `half2` tiles `B[k]` before `VKQ += B @ tile_V`. Any weight below the FP16 subnormal underflow threshold ($2^{-25} \approx 3 \times 10^{-8}$, i.e., `logit - max < -17.33`) or masked out by causal/SWA masks rounds to literal bitwise `±0.0h`. Deferring non-`F16` (`Q8_0`, `Q4_0`, `F8_E4M3`) `V` tile loads until after `B[k]` is formed and checking `__syncthreads_and((bits & 0x7FFF7FFFu) == 0)` exploits the exact identity $0.0\text{h} \cdot V \equiv 0.0\text{h}$ to **skip global `V` reads, dequantization, and `P@V` Tensor Core MMA completely** — with **0 ULP error (`+0.000000` 16K PPL diff)**.
2. **Bit-Exact IEEE-754 FP16 Magic-Bias `Q8_0`/`Q4_0` Dequantization (`fattn-common.cuh`):**  
   Replaces scalar `int8_t → int32_t → float → half` (`I2F`/`F2F`) conversion (~45–50 instructions per 8 elements) with direct IEEE-754 FP16 exponent $2^{10}=1024$ (`0x6400`) mantissa bit-packing via `__byte_perm(..., 0x64006400u, 0x5150 / 0x5352)` + `__hadd2(-1152.0h)` (or `-1032.0h` for `Q4_0` nibbles) + `__hmul2(d2, ...)`. Cuts dequant ALU by **~3.5×** with **zero `I2F`/`F2F` stalls** and **100% bit-exactness** for all 256 `int8` and 16 `int4` values — unleashing true 2× `q4_0` bandwidth scaling (**`q4_0 @ 120K`** now beats `q8_0 @ 120K`: **`61.53` vs `60.64 tok/s`**!).
3. **Native `GQA=16` (`ncols2=16`, `DKQ=128`) FlashAttention (`fattn.cu`, `fattn-mma-quant-*.cu`, `fattn-mma-f16.cuh`):**  
   Upstream caps `DKQ=128` at `ncols2=8`, forcing 16:1 GQA architectures (`Muse-Glimmer-30B`, `Qwen3-30B`, `Gemma-3/4`, `Llama-4`) to execute **2× redundant KV passes** at `b=1..4`. Instantiating `(128, 128, {1,2,4}, 16)` across `F16`, `Q8_0`, `Q4_0`, and `F8_E4M3` halves small-batch KV reads with zero extra registers or shared memory. Together, #1–#3 cut 120K `q4_0` FlashAttention latency by **-56.3%** (`+17.04%` full-model `tg64`).
4. **MMA-Only `Tile-Spec {0,1,2,3,7,15}` + Exact Bellman 1D Viterbi Expected-Length DP (`common/speculative.cpp`):**  
   - **MMA-Only `Tile-Spec` (`LLAMA_DFLASH2_TILE_SPEC=1`):** Leaves SIMT `mmvq` (`b=1..4`) untouched while snapping Tensor Core `mmq-few` drafts strictly to Blackwell MMA tile boundaries (`b=5..8 → 8`, `b=9..16 → 16`), collapsing 16 variable graph shapes to **6** (`-60 MiB` VRAM, 2×–4.7× higher CUDA Graph hit rate) while filling already-paid MMA columns with real DFlash-2 candidates.
   - **Exact Bellman 1D Viterbi DP (`LLAMA_DFLASH2_VITERBI=1`):** Solves $E[i][u] = \max_v P_i(v \mid u)(1 + E[i+1][v])$ backward across DFlash-2's $15 \times 16 \times 16$ transition lattice in `<5 µs` CPU, maximizing provably optimal expected accepted draft length while keeping greedy verification 100% lossless.
5. **Configurable 600 s CUDA Graph TTL (`ggml-cuda.cu`, `GGML_CUDA_GRAPH_TTL_SEC=600`):**  
   Replaces upstream's hardcoded 10-second graph eviction timer (which triggered ~300 ms re-capture storms on every interactive turn) with a 10-minute TTL while using less total VRAM than v5.2's 16-shape cache.
6. **All v1–v5.2 Innovations Retained + 23 Empirical Negative Ablations:**  
   Includes v5.2's 57/57 inlined fused `gate+up+SwiGLU` `mmq-few`, tile-aligned `ngram63`, and `#36248` yield-worker fix; v5.1's 100% Tensor Core `mmq-few` (`b=5..32`, peak `1,010.1 tok/s`); v5.0 Multi-Shape CUDA Graph Cache; v4.0 Native Quantized MMA FA + Hybrid SWA-F16 KV (`128K–256K -np 2`); v1–v2 95.2% GDDR7 roofline decode (`70.83 tok/s`); plus two new **v6.0** negative feasibility proofs (`#22 DFlash-Tree` exact oracle: `-21%..-45%` at `B=32/64` due to 38.5% Turkish top-16 miss; `#23 Adaptive Draft-Skip`: `-2..-6 tok/s` on Turkish).

---

## v6.0 Benchmark Summary (RTX 5070 Ti 16 GB, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

### 1. Stock (CUDA 12.4) → v6.0.0 End-to-End Progression

| Workload | Stock (CUDA 12.4) | v5.2.0 | **v6.0.0** | Total Gain / Quality |
| :--- | ---: | ---: | ---: | :--- |
| Cold startup | ~90 s *(PTX JIT)* | `6.1–7.0 s` | **`6.1–7.3 s`** | **~13–15× faster** |
| Raw single-token (`tg128` @ `d=0`) | `61.8 tok/s` | `70.8 tok/s` | **`70.8 tok/s`** | **95.2%** of measured GDDR7 ceiling |
| Raw 120K decode (`tg64`, `q8_0` / `q4_0`) | `~42 tok/s` | `54.7` / `52.6 tok/s` | **`60.6`** / **`61.5 tok/s`** | **`+10.8%` / `+17.0%`** vs v5.2 (**-56.3%** FA time!) |
| Spec verification (`pp16` / `pp32`) | `504` / — tok/s | `712` / `960 tok/s` | **`739.4`** / **`986.2 tok/s`** *(peak `1,010`)* | **+47%** on `pp16`, 57/57 fused FFN |
| Fresh Python (`B-Tree`, 256 tok) | `~58 tok/s` | `288.4 tok/s` | **`287.5 tok/s`** *(peak `293.8`)* | **~5.0×** *(100% char-identical)* |
| Fresh Turkish (220 tok) | `~58 tok/s` | `75.8 tok/s` | **`81.6 tok/s`** *(peak `81.7`)* | **`+7.64%`** vs v5.2 |
| Realistic code edit (480 tok) | `~60 tok/s` | `852.8 tok/s` | **`874.1 tok/s`** *(peak `879.5`)* | **~14.6×** *(100% char-identical)* |
| **60,279-tok 5-Needle NIAH** (160 tok) | `~48 tok/s` | `217.9 tok/s` | **`253.8 tok/s`** *(peak `258.3`)* | **`+16.45%`** vs v5.2 (**~5.3×**), **10/10 recall** |
| **105,770-tok (112K) 5-Needle NIAH** (160 tok) | `~35 tok/s` | `112.9 tok/s` | **`125.0 tok/s`** *(peak `126.0`)* | **`+10.73%`** vs v5.2, **10/10 recall** |
| Max GPU context (`-np 2` + spec + vision) | 128K *(tight)* | 128K / 256K | **128K (`14.49 GiB`) / 256K (`14.53 GiB`)** | **2× context**, **`+0.000000`** 16K PPL parity |

### 2. Long-Context Raw Decode (`llama-bench tg64`, `LLAMA_KV_SWA_F16=1`, FA ON)

| KV Cache | Context | v5.2 | **v6.0** | Speedup | FA Time Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `q8_0 / q8_0` | `60,000` | `59.83 ± 1.64 tok/s` | **`62.74 ± 1.77 tok/s`** | **+4.86%** | `-29.5%` (`2.61 → 1.84 ms`) |
| `q8_0 / q8_0` | `120,000` | `54.71 ± 1.80 tok/s` | **`60.64 ± 1.79 tok/s`** | **+10.84%** | `-42.8%` (`4.18 → 2.39 ms`) |
| `q4_0 / q4_0` | `60,000` | `57.96 ± 1.18 tok/s` | **`63.18 ± 1.60 tok/s`** | **+9.01%** | `-45.1%` (`3.15 → 1.73 ms`) |
| **`q4_0 / q4_0`** | **`120,000`** | `52.57 ± 0.61 tok/s` | **`61.53 ± 1.20 tok/s`** | **+17.04%** | **`-56.3%`** (`4.92 → 2.15 ms`) |

### 3. Final 2-Round Interleaved ABBA Live E2E (`v5.2` vs `v6.0`, `-c 131072`, `q8_0/SWA-F16`, `temp=0, seed=42`)

| Unseen Live Workload | v5.2 | **v6.0 (Avg / Peak)** | Delta vs v5.2 | Quality Verification |
| :--- | ---: | ---: | ---: | :--- |
| **60,279-Token 5-Needle NIAH** | `217.91 tok/s` | **`253.77` / `258.28 tok/s`** | **+16.45%** | **`eq=True`**, **10/10 exact recall** |
| **105,770-Token 5-Needle NIAH** | `112.90 tok/s` | **`125.01` / `125.98 tok/s`** | **+10.73%** | **`eq=True`**, **10/10 exact recall** |
| **Fresh Turkish** (220 tok) | `75.82 tok/s` | **`81.61` / `81.68 tok/s`** | **+7.64%** | `acc 88 → 100` *(1e-4 tie flip)* |
| **Realistic Code Edit** (480 tok) | `852.76 tok/s` | **`874.05` / `879.50 tok/s`** | **+2.50%** | **`eq=True`** (100% char-identical) |
| **Fresh Python** (`B-Tree`, 256 tok) | `288.37 tok/s` | **`287.53` / `289.19 tok/s`** | `-0.29%` | **`eq=True`** (100% char-identical) |

### 4. Strict Zero-Quality-Loss Perplexity Parity (`c=16,384`, `SWA-F16`, `b=16`, `v5.2` vs `v6.0`)

| KV Cache | v5.2 PPL | **v6.0 PPL** | PPL Delta |
| :--- | ---: | ---: | ---: |
| `q8_0 / q8_0` (`SWA-F16`, `b=16`) | `1.968500` | **`1.968500`** | **`+0.000000`** *(Bit-Exact)* |
| `q4_0 / q4_0` (`SWA-F16`, `b=16`) | `1.979300` | **`1.979300`** | **`+0.000000`** *(Bit-Exact)* |

### 5. Production Launcher Smoke Tests (16 GB RTX 5070 Ti, All Layers GPU-Resident + CPU Vision `mmproj`)
- **128K `-np 2` (`q8_0/q8_0 + SWA-F16 + mmproj`):** PASS — `14,494 / 16,303 MiB` VRAM, HTTP 200 vision + Cascade Speculation
- **256K `-np 2` (`q4_0/q4_0 + SWA-F16 + mmproj`):** PASS — `7.3 s` boot, `14,533 / 16,303 MiB` VRAM, Cascade Speculation

---

## Quick Start

### 1. Build from Source Patch (Windows or Linux, RTX 5070 / 5070 Ti / 5080 / 5090)
Base commit: `ggml-org/llama.cpp` @ `9835ebd` (requires CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja).
- **Windows:** `scripts\build-sm120-windows.bat`
- **Linux:** `bash scripts/build-sm120-linux.sh`

Or download the prebuilt Windows **v6.0.0** drop-in binaries from [GitHub Releases (`v6.0.0`)](https://github.com/batuhanerenler/blackwell-iq-fused-gemv/releases/tag/v6.0.0):
- `ggml-cuda.dll` (48.71 MB, CUDA 13.0 `sm_120a`: Exact-V-Skip, Magic-Bias Q8/Q4 FA, GQA=16, 600 s Graph TTL, 57/57 fused `mmq-few`, SHA256: `B4E23BD37A6301B8C101BE53DDBEBFBD58FA25854568EAD81A4FFCCA48390AB4`)
- `llama-common.dll` (9.29 MB: MMA-Only `Tile-Spec` + Exact Bellman 1D Viterbi DP, SHA256: `11CF8BA3103D96FADAB4738ACD44E017FD8BC1411320356DB0799080AE074809`)
- `llama-server-impl.dll` (4.70 MB: upstream `#36248` yield-worker fix, SHA256: `936C0ACFA8AADCB907ACC611FEC16F1CCC2A1AB30D225AB18A240C23A0D07A34`)
- `llama-server.exe` (11 KB, SHA256: `7EDDF5CE4F84CB980B5E5A2D00D68DBA31BFA097D330A553B0F0315D7D24AD0C`)
- `llama.dll` (3.66 MB: Hybrid `LLAMA_KV_SWA_F16=1` + `#36012` RoPE K-shift fix, SHA256: `8389EE6CE794F26C7EEF32E3C5D03774E85B5D79BD413B8F95F9FB3D89CB68CB`)

### 2. Launch v6.0 Optimal Server on RTX 5070 Ti 16 GB
```bat
scripts\start-muse-5070ti.bat path\to\bin-sm120 path\to\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf path\to\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```
*(Sets `LLAMA_KV_SWA_F16=1` and launches 128K `-np 2` `q8_0/q8_0` + Cascade `ngram-mod(n_max=63),draft-dflash2` with MMA-Tile, 1D Viterbi DP, Exact V-Skip, Magic-Bias FA, GQA=16, and 600 s Graph TTL enabled by default; swap `-c 262144 -ctk q4_0 -ctv q4_0` for 256K mode or add `--mmproj models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --no-mmproj-offload` for 0-VRAM vision support.)*

Runtime toggles (all default-on in v6.0):
- `LLAMA_DFLASH2_TILE_SPEC=1` (MMA-Only Tile-Spec `{0,1,2,3,7,15}`)
- `LLAMA_DFLASH2_VITERBI=1` (Exact Bellman 1D Viterbi DP)
- `GGML_CUDA_GRAPH_TTL_SEC=600` (10-minute CUDA Graph cache TTL)
- `GGML_CUDA_MMQ_FEW_FUSION=1` (57/57 fused `gate+up+SwiGLU` `mmq-few`)
- `LLAMA_KV_SWA_F16=1` (Hybrid SWA-F16 KV cache)

---

## Verification & Benchmarks

- **v5.2 Interleaved ABBA Fused `mmq-few`, PPL Parity, & Live E2E:** `python benchmarks/bench_v52.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex`
- **v5.1 Interleaved `llama-bench` (`pp5..pp32`) & 16K PPL Parity:** `python benchmarks/bench_v51.py --base-bin ... --new-bin ... --model ... --corpus paper/paper.tex`
- **v5.0 Tensor Core `mmq-few`, Multi-Shape CUDA Graph, & Cascade NIAH:** `python benchmarks/bench_v5.py --bin-dir bin-sm120 --model ... --draft ...`
- **v4.0 KV Cache 16K PPL, 0/64K/112K scaling, & 47K NIAH:** `python benchmarks/bench_kv_v4.py --bin-dir bin-sm120 --model ... --draft ... --corpus paper/paper.tex --swa-f16`
- **Multi-batch weight perplexity parity (`b = 1..256`):** `python benchmarks/verify_equivalence.py --model ... --stock-dir ... --custom-dir ...`
- **Empirical Shannon entropy bound:** `python benchmarks/measure_entropy.py path/to/model.gguf`

---

## Citation

```bibtex
@misc{erenler2027blackwelliq,
  title  = {Full-Stack 16 GB Blackwell LLM Inference (v6.0): Bit-Exact FP16-Zero V-Skip FlashAttention, IEEE-754 Magic-Bias Quantized KV, Native GQA=16, MMA Tile-Spec, and Exact Viterbi DFlash-2 Decoding},
  author = {Batuhan Erenler},
  year   = {2027},
  url    = {https://github.com/batuhanerenler/blackwell-iq-fused-gemv}
}
```
