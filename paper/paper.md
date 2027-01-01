# Full-Stack 16 GB Blackwell LLM Inference (v6.0): Bit-Exact FP16-Zero V-Skip FlashAttention, IEEE-754 Magic-Bias Quantized KV, Native GQA=16, MMA Tile-Spec, and Exact Viterbi DFlash-2

**Author:** Batuhan Erenler  
**Date:** January 2027  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, Blackwell, 70 SMs, 48 MB L2, 896 GB/s nominal GDDR7)  
**Target Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (27.85B params, 9.924 GB GPU weights, 13 mixed quant formats, 39 SWA `window=2048` + 13 Global layers, 32 Q / 2 KV = 16:1 GQA, `DKQ=128`) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.755 GiB, 5 layers)  
**Base Commit:** `ggml-org/llama.cpp` @ `9835ebd` (CUDA Toolkit 13.0.88, Driver 610.88 / CUDA 13.3 runtime)  
**Repository:** https://github.com/batuhanerenler/blackwell-iq-fused-gemv  

---

## Abstract

Running frontier 30B-class reasoning and coding models locally on a consumer 16 GB GPU across 128K–256K context windows hits five successive walls: (1) heterogeneous 1.5–4-bit GSQ-RCO weight dequantization & mixed-precision fusion (v1–v2: **70.83 ± 0.36 tok/s** single-token decode = **95.2%** of the measured **807.9 GB/s** GDDR7 ceiling, empirical Shannon entropy proof of **97.25%–99.78%**), (2) the 74.4 tok/s DRAM bandwidth wall (v3: **DFlash-2** dynamic drafting with `--spec-draft-p-min 0.50`), (3) long-context KV cache scratch allocation & precision degradation (v4: **Native In-Tile Dequant MMA FlashAttention** reclaiming ~800 MiB VRAM + **Hybrid SWA-F16 KV**), (4) speculative verification throughput & FFN fusion (v5.0–v5.2: **Multi-Shape CUDA Graph Cache**, **100% INT8 Tensor Core `mmq-few` (`b=5..32`)**, **57/57 inlined fused `gate+up+SwiGLU` `mmq-few` (`ncg=2`)**, **tile-aligned `ngram63`**, and upstream `#36248`/`#36325`/`#36012`), and (5) **long-context quantized FlashAttention ALU/bandwidth overhead and variable-shape CUDA Graph thrashing (v6.0)**.

In **v6.0**, five mathematically lossless inventions eliminate the remaining long-context and speculative runtime bottlenecks:
1. **Bit-Exact FP16-Zero V-Tile Pruning (`Exact-BB-FA` — `fattn-mma-f16.cuh`):** Exploits $0.0\text{h}\cdot V \equiv 0.0\text{h}$ whenever every `half2` softmax weight in a 64-row KV tile underflows to `±0.0h` ($s_{j,k} - m_j < -17.33$ or masked), skipping global `V` loads, dequantization, and `P@V` Tensor Core MMA with **0 ULP error**.
2. **Bit-Exact IEEE-754 FP16 Magic-Bias `Q8_0`/`Q4_0` Dequant (`fattn-common.cuh`):** Replaces scalar `I2F`/`F2F` pipelines with `0x6400` ($2^{10}=1024$) mantissa packing (`__byte_perm` + `HADD2` + `HMUL2`), cutting dequant ALU by ~3.5× with 100% bit-exactness across all 256 `int8` and 16 `int4` values.
3. **Native `GQA=16` (`ncols2=16`, `DKQ=128` — `fattn.cu`, `fattn-mma-quant-*.cu`):** Eliminates 2× redundant KV reads at `b=1..4` on 16:1 GQA architectures with zero extra registers or shared memory.
4. **MMA-Only `Tile-Spec {0,1,2,3,7,15}` + Exact Bellman 1D Viterbi Expected-Length DP (`common/speculative.cpp`):** Collapses 16 variable target graph shapes to 6 (`-60 MiB` VRAM) while filling already-paid MMA columns and solving $E[i][u]=\max_v P_i(v\mid u)(1+E[i+1][v])$ in `<5 µs` CPU.
5. **600 s CUDA Graph TTL (`ggml-cuda.cu`, `GGML_CUDA_GRAPH_TTL_SEC=600`):** Eliminates upstream's 10-second graph eviction storm across interactive multi-turn sessions.

Together, **v6.0** delivers **+17.04%** raw 120K `q4_0` decode (`52.57 → 61.53 tok/s`, **-56.3%** FA latency), **+10.84%** raw 120K `q8_0` decode (`54.71 → 60.64 tok/s`, **-42.8%** FA latency), **+16.45%** live 60K 5-Needle NIAH (`217.91 → 253.77 tok/s`, peak **`258.28 tok/s`**, **10/10 recall**), **+10.73%** live 112K (`105,770`-token) 5-Needle NIAH (`112.90 → 125.01 tok/s`, peak **`125.98 tok/s`**, **10/10 recall**), **+7.64%** Turkish (`75.82 → 81.61 tok/s`), and **+2.50%** code editing (`852.76 → 874.05 tok/s`, peak **`879.50 tok/s`**), with **`+0.000000` bit-exact 16K PPL parity** on both `q8_0` (`1.9685 == 1.9685`) and `q4_0` (`1.9793 == 1.9793`).

---

## 1. Foundations (v1–v5.2 Summary)

- **Roofline & Entropy (v1–v2):** Measured **807.9 GB/s** sustained GDDR7 bandwidth (`~74.4 tok/s` ceiling); Shannon entropy **97.25%–99.78%** rules out lossless weight compression; idle `tg128` reaches **70.83 ± 0.36 tok/s** (95.2% of ceiling).
- **KV Cache & DFlash-2 (v3–v4):** Native in-tile dequant MMA FlashAttention reclaims ~800 MiB scratch VRAM (`+0.00000` 16K PPL parity); `LLAMA_KV_SWA_F16=1` reaches lossless F16-level 16K PPL (`1.1986`) and fits **128K–256K `-np 2` + DFlash-2 + Vision** inside 16 GB VRAM.
- **100% Tensor Core `mmq-few`, 57/57 Fused FFN, & Cascade (v5.0–v5.2):** Multi-Shape CUDA Graph Cache (32-slot LRU), 100% `mmq-few` (`b=5..32`, upstream PR `#36331`, `pp32` peak `1,010.1 tok/s`), 57/57 inlined fused `gate+up+SwiGLU` `mmq-few` (`ncg=2`, `pp16` `739.4 tok/s`, peak `758.4`), tile-aligned `ngram63` (`b=64`), and `#36248`/`#36325`/`#36012`.

---

## 2. v6.0 Results (`v5.2` → `v6.0`, RTX 5070 Ti 16 GB)

### 2.1 Raw Long-Context Decode (`llama-bench tg64`, `SWA-F16`, FA ON)
- **`q8_0 / q8_0` @ 60K:** `59.83 → 62.74 tok/s` (**+4.86%**, FA latency `-29.5%`)
- **`q8_0 / q8_0` @ 120K:** `54.71 → 60.64 tok/s` (**+10.84%**, FA latency `-42.8%`)
- **`q4_0 / q4_0` @ 60K:** `57.96 → 63.18 tok/s` (**+9.01%**, FA latency `-45.1%`)
- **`q4_0 / q4_0` @ 120K:** `52.57 → 61.53 tok/s` (**+17.04%**, FA latency **`-56.3%`** — `q4_0` now beats `q8_0` at 120K!)

### 2.2 Interleaved 2-Round ABBA Live E2E (`-c 131072`, `q8_0/SWA-F16`, `temp=0, seed=42`)
- **`NIAH_60K` (`60,279` tok):** `217.91 → 253.77 tok/s` (**+16.45%**, peak **`258.28`**, `eq=True`, **10/10 recall**)
- **`NIAH_112K` (`105,770` tok):** `112.90 → 125.01 tok/s` (**+10.73%**, peak **`125.98`**, `eq=True`, **10/10 recall**)
- **`FRESH_TR` (220 tok):** `75.82 → 81.61 tok/s` (**+7.64%**, `acc 88 → 100`)
- **`CODE_EDIT` (480 tok):** `852.76 → 874.05 tok/s` (**+2.50%**, peak **`879.50`**, `eq=True`)
- **`FRESH_PY` (256 tok):** `288.37 → 287.53 tok/s` (peak **`289.19`**, `eq=True`)

### 2.3 Strict Zero-Loss Verification & Production Launchers
- **16K PPL (`b=16`, `SWA-F16`):** `q8_0` `1.9685 == 1.9685` (**`+0.000000`**), `q4_0` `1.9793 == 1.9793` (**`+0.000000`**).
- **128K `-np 2` (`q8_0/SWA-F16 + mmproj`):** PASS (`14,494 / 16,303 MiB` VRAM, vision HTTP 200).
- **256K `-np 2` (`q4_0/SWA-F16 + mmproj`):** PASS (`7.3 s` boot, `14,533 / 16,303 MiB` VRAM).

---

## 3. Twenty-Three Empirically Rejected Optimizations (v1–v6.0)

Includes v1–v5.2 ablations `#1–#21` plus two new **v6.0** exact-oracle refutations:
- **`#22 [v6.0]` `DFlash-Tree` Multi-Branch Tree Verification (`B = 16..64`):** Exact offline oracle across 183 real dumped $15\times 16\times 16$ DFlash-2 lattices (`0/183` alignment errors) proved `B=32/64` is **`-21%` to `-45%` slower** (Turkish depth-1 recall is only `top1=37.7% / top2=44.6% / top16=61.5%` with severe overconfidence `59.9% → 23.8%`, while Python is already saturated at `top1=96.8%`).
- **`#23 [v6.0]` Adaptive Draft-Skip on 0-Accept Streaks:** Skipping DFlash-2 for `2–4` steps after `2–3` consecutive 0-accept steps lost **`-2` to `-6 tok/s`** on Turkish because even low-accept DFlash-2 averages `1.67 tok / 17.9 ms` (`93 tok/s`) vs pure `b=1` (`70.9 tok/s`).
