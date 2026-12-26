# Reaching 95% of Measured GDDR7 Bandwidth on Consumer Blackwell GPUs: Lossless Mixed-Precision IQ/K-Quant CUDA Kernel Fusion and Full-Stack 128K-Context Optimization for 30B LLMs

**Author:** Batuhan Erenler  
**Date:** December 2026  
**Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16 GB (Blackwell `sm_120a`, 70 SMs, 48 MB L2, 256-bit GDDR7)  
**Code & Artifacts:** [`github.com/batuhanerenler/blackwell-iq-fused-gemv`](https://github.com/batuhanerenler/blackwell-iq-fused-gemv)

---

## Abstract

Deploying frontier 30B-class language models locally on consumer 16 GB GPUs with long context windows (128K tokens) requires extreme low-bit quantization such as Guided Sensitivity Quantization with Rate-Constrained Optimization (GSQ-RCO), which assigns heterogeneous 1.5-to-4-bit quantization formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_0`, `Q2_K`, `Q3_K`) to individual projection matrices within every transformer layer. While GSQ-RCO recovers up to 99.7% of BF16 accuracy at ~3.06 bits per weight, existing `llama.cpp` CUDA kernels suffer from three compounding bottlenecks on NVIDIA Blackwell (`sm_120a`) consumer GPUs: (1) PTX JIT and Kepler-era integer sign-unpacking instructions that emit ~210 SASS instructions per 8 `IDP` (DP4A) ops, (2) L1 cache thrashing between streaming weights and global lookup tables (LUTs), and (3) complete failure of FFN `up + gate + SwiGLU` and attention projection fusion whenever paired matrices use different quantization types (43 of 52 layers in Muse Glimmer 1.5 30B).

We present an end-to-end, **strictly lossless** optimization stack and a set of custom `sm_120a` CUDA kernels for `ggml-cuda`. First, we establish the true hardware roofline by measuring sustained read-only 512 MB GDDR7 streaming bandwidth (**807.9 GB/s**, 90.2% of the 896 GB/s nominal spec), placing the real physical decode ceiling for 9.924 GB of GPU weights plus non-GEMV operations at **~74.4 tok/s**. Second, we introduce: (a) mathematically bit-exact zero-carry two's-complement sign negation exploiting verified nonzero byte bounds (`[1, 62]`) across all five IQ2/IQ3 LUTs; (b) aligned 32-bit funnelshift loads (`__funnelshift_r`) eliminating 16-bit `LDG.E.U16` sequences; (c) single-DP4A `Q3_K` unpacking (`16 → 8` DP4A); (d) static `__shared__` LUT caching (`LDS`) with Blackwell-specific MMVQ scheduling (`small_k = false`, `rpb = 2`); (e) a unified **52/52-layer mixed-precision fused `FFN_UP + FFN_GATE + SwiGLU` and dual-output `attn_q + attn_gate` kernel** covering 11 quantization types (including 64-element `Q2_0`) with sequential two-K-loop register isolation (`≤ 64` regs, `LOCAL: 0`, **755–788 GB/s** sustained); and (f) fused `unary_mul` (`sigmoid/silu * x`) with direct `block_q8_1` scratch output eliminating 52 `quantize_row_q8_1_cuda` launches per token. Combined with native `sm_120a` compilation, FP8 (`f8_e4m3`) unified 128K KV cache, and zero-VRAM `ngram-mod` speculative decoding, single-token decode improves from **61.8 tok/s** (CUDA 12.4 PTX baseline) and **65.40 ± 0.44 tok/s** (stock native `sm_120a`) to **70.83 ± 0.36 tok/s** (**+14.6%** overall, **+8.3%** over native `sm_120a`, **~95% of the measured silicon ceiling**), live server generation improves **+12.5%** (`56.66 → 63.73 tok/s`), and `ngram-mod` code-editing reaches **176.35 tok/s** — with **0.0000 perplexity delta** (`b=1` PPL `2.6624` vs `2.6624`; `b=256` PPL `2.6546` vs `2.6546`) and **100% character-identical deterministic outputs**. We also document six concrete negative results observed on real `sm_120` hardware.

---

## 1. Introduction & Motivation

Running a 30B-parameter reasoning and coding model locally with a **128K context window** inside a **16 GB VRAM** budget (e.g., NVIDIA RTX 5070 Ti) sits right on the edge of physical feasibility. Recent sensitivity-aware mixed-precision methods such as **GSQ-RCO** (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`, `IQ3_XXS`, 27.85B total parameters, 11.75 GiB on disk) keep the BF16 embedding table (`2.50 GiB`) in host RAM and place **9.924 GB (9.24 GiB)** of mixed-precision transformer weights on the GPU, leaving ~6.5 GB of VRAM for KV cache, compute buffers, and desktop overhead.

However, out-of-the-box inference on RTX 5070 Ti (`sm_120a`) suffers from three distinct layers of inefficiency:
1. **Binary & Runtime Layer:** Stock Windows prebuilt binaries compiled with CUDA 12.4 (`sm_90` PTX) incur a ~90-second PTX JIT cold-start penalty on Blackwell and execute generic Ampere/Hopper tuning tables (**61.8 tok/s**).
2. **Context & Decoding Layer:** FP16 KV cache cannot hold 128K tokens alongside a 9.24 GiB model in 16 GB VRAM, and autoregressive single-token decoding leaves repetitive code-editing patterns unexploited.
3. **CUDA Kernel & Graph-Fusion Layer:** Even after native `sm_120a` compilation (**65.40 tok/s**), `ggml-cuda` leaves substantial GDDR7 bandwidth unused because IQ2/IQ3/Q3_K dequantization is instruction-bound on Blackwell, global LUT lookups contend with weight streams in L1, and heterogeneous GSQ-RCO tensor pairs defeat `llama.cpp`'s same-type FFN/attention fusion rules in **43 of 52 layers**.

This paper systematically diagnoses each bottleneck using SASS disassembly, cold-VRAM microbenchmarks, and asynchronous CUDA event profiling, then delivers a verified, strictly lossless full-stack solution.

---

## 2. Hardware Roofline & GSQ-RCO Workload Characterization

### 2.1 True Measured GDDR7 Bandwidth Ceiling (896 GB/s Spec vs 807.9 GB/s Reality)

Marketing specifications list the RTX 5070 Ti (256-bit GDDR7 @ 28 Gbps) at **896 GB/s**. Autoregressive LLM decoding (`batch = 1`) is overwhelmingly read-only weight streaming. Using our standalone read-only streaming benchmark (`benchmarks/bench_stream.cu`, 512 MB buffer = >10× the 48 MB L2 cache, `float4` coalesced loads across `70 × 8` blocks):

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Advertised GDDR7 peak bandwidth | 896.0 GB/s | Theoretical pin rate |
| **Measured 512 MB read-only streaming ceiling** | **807.9 GB/s** | 90.2% of nominal spec (`bench_stream.cu`) |
| Best observed GEMV kernel bandwidth (`IQ4_XS` LM head, 714 MB) | **845.6 GB/s** | `rpb = 2`, large contiguous rows (`6656 × 202048`) |
| GPU-resident model weights (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`) | **9.924 GB** | 9.24 GiB (`token_embd` 2.50 GiB in CPU RAM) |
| Pure DRAM weight-read floor (`9.924 GB / 807.9 GB/s`) | **12.28 ms/tok** | Zero compute, zero non-GEMV ops (`81.4 tok/s`) |
| Non-GEMV ops floor (52× FA, 104× KV write, 208× RMSNorm/RoPE, 52× unary) | **~1.15 ms/tok** | Measured under CUDA Graph execution |
| **True End-to-End Physical Silicon Ceiling** | **~13.43 ms/tok (~74.4 tok/s)** | Realistic upper bound without reducing weight bytes |

This immediately corrects naive expectations: a 90 tok/s figure computed from `896 GB/s` ignores both the ~90% real GDDR7 read efficiency and ~1.15 ms of mandatory attention, normalization, and KV-cache work.

### 2.2 Exact Mixed-Precision Tensor & Layer Distribution

Running `benchmarks/inspect_gguf_types.py` on `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (52 transformer layers, `d_model = 6656`, `d_ff = 19968`, `d_attn = 4096`, `vocab = 202048`) reveals why optimizing only `IQ3_XXS` is insufficient:

| Quant Type | Tensors (GPU) | Bytes (GB) | % of GPU Weights | Dominant 2D Shapes (`K × N`) |
| :--- | ---: | ---: | ---: | :--- |
| `IQ3_S` | 65 | 2.396 | **24.1%** | `4096×6656 (19)`, `6656×19968 (18)`, `19968×6656 (18)`, `6656×4096 (10)` |
| `IQ3_XXS` | 61 | 2.133 | **21.5%** | `6656×19968 (25)`, `6656×4096 (15)`, `19968×6656 (12)`, `4096×6656 (9)` |
| `IQ2_S` | 48 | 1.570 | **15.8%** | `6656×19968 (28)`, `6656×4096 (11)`, `19968×6656 (6)`, `4096×6656 (3)` |
| `Q3_K` | 30 | 0.896 | **9.0%** | `4096×6656 (12)`, `19968×6656 (7)`, `6656×4096 (6)`, `6656×19968 (5)` |
| `IQ4_XS` | 9 | 0.886 | **8.9%** | `6656×202048 (1)` (LM head, 714.4 MB), `4096×6656 (5)` |
| `Q2_K` | 23 | 0.691 | **7.0%** | `6656×19968 (11)`, `6656×4096 (6)`, `19968×6656 (4)` |
| `IQ2_XS` | 22 | 0.387 | **3.9%** | `6656×4096 (11)`, `6656×19968 (8)`, `19968×6656 (2)` |
| `IQ2_XXS` | 19 | 0.242 | **2.4%** | `6656×4096 (12)`, `6656×19968 (7)` |
| `Q8_0` | 104 | 0.188 | **1.9%** | `attn_k`, `attn_v` (`6656×256`) |
| `Q2_0` | 8 | 0.180 | **1.8%** | `6656×19968 (3)`, `6656×4096 (3)`, `19968×6656 (1)`, `4096×6656 (1)` |
| `IQ1_M` / `IQ1_S` / `Q4_K` | 28 | 0.349 | **3.5%** | Mixed attention & FFN projections |
| **Total GPU Weights** | **417** | **9.924** | **100.0%** | **4.820 GB alone in `ffn_up + ffn_gate` (48.6%)** |

**Critical Structural Finding (Heterogeneous FFN Pairs):**  
Across the 52 transformer layers, **only 9 layers** share `ffn_up->type == ffn_gate->type` (`IQ3_XXS/IQ3_XXS: 4`, `IQ3_S/IQ3_S: 2`, `IQ2_S/IQ2_S: 2`, `Q2_K/Q2_K: 1`). In **43 of 52 layers (82.7%)**, `ffn_up` and `ffn_gate` have **different quantization formats** (e.g., `Q2_K + IQ2_S`, `IQ3_S + IQ3_XXS`, `IQ2_S + IQ3_XXS`, `Q3_K + IQ1_M`, `Q2_0 + IQ3_S`). Because upstream `llama.cpp` strictly requires `ffn_up->src[0]->type == ffn_gate->src[0]->type` and identical byte strides, **43/52 FFN blocks run unfused** (3 kernels + 2 FP32 writes + 2 FP32 reads per layer = 86 redundant launches and 10.3 MB of intermediate FP32 traffic per token). A similar heterogeneity affects `attn_q` and `attn_gate` (`6656 × 4096`), preventing single-launch grouping in ~45/52 layers.

---

## 3. Full-Stack System Optimizations (Zero Quality Loss)

Before writing custom CUDA kernels, we optimize the compilation, memory layout, speculative decoding, and coding harness layers:

1. **Native Blackwell `sm_120a` Compilation (CUDA 13.0 + AVX-512):**  
   Compiling `llama.cpp` (commit `9835ebd`) directly with `-DCMAKE_CUDA_ARCHITECTURES=120-real` (which maps to `120a-real`), `-DGGML_NATIVE=ON` (AVX-512 on Ryzen 7 7800X3D), and selective FlashAttention quant pairs (`f8_e4m3-f8_e4m3;q8_0-q8_0;f16-f16;q4_0-q4_0`) completely eliminates the ~90-second PTX JIT cold-start delay and raises clean idle `tg128` decode from **61.8 → 65.40 ± 0.44 tok/s** (+5.8%).
2. **128K Context in 16 GB VRAM via Native FP8 Unified KV Cache:**  
   Muse Glimmer 1.5 30B uses Grouped Query Attention with narrow `K/V` projections (`6656 × 256`, 2 KV heads × 128 head dim). Enabling FlashAttention (`-fa on`) with native Blackwell FP8 KV cache (`-ctk f8_e4m3 -ctv f8_e4m3`) and `--kv-unified -np 2 -c 131072` stores a full 128K unified context cleanly alongside the 9.24 GiB weights inside 16 GB VRAM.
3. **Zero-VRAM Speculative Decoding (`--spec-type ngram-mod`):**  
   Unlike draft-model speculative decoding (which consumes 1–2 GB of scarce VRAM), `ngram-mod` requires **0 MB VRAM**, dynamically drafts continuations from n-grams in the active prompt/context, and verifies multi-token drafts in a single forward pass (`ne11 = 2..4`). Because verification accepts only tokens matching the exact target distribution, output is **mathematically lossless**. On code-editing tasks, `ngram-mod` boosts effective throughput to **176.35 tok/s** (`145/242` draft tokens accepted).
4. **Agentic Coding Harness (`Pi`):**  
   Configuring `Pi` (`configs/pi-models.example.json`) with `thinkingFormat: "chat-template"` and `thinkingLevelMap` (`low` / `medium` / `high` / `xhigh` mapped to `reasoning_effort`) unlocks Muse Glimmer's native multi-level reasoning directly over the local OpenAI-compatible `llama-server` endpoint.

---

## 4. Custom Blackwell `sm_120a` CUDA Kernel Engineering

All custom kernel changes reside in 7 files in `ggml/src/ggml-cuda/` (exported as [`patches/blackwell-sm120-iq-fused.patch`](../patches/blackwell-sm120-iq-fused.patch)).

### 4.1 SASS Anatomy of the Stock `IQ3_XXS` Bottleneck

Disassembling stock `sm_120a` `vec_dot_iq3_xxs_q8_1` via `cuobjdump --dump-sass` exposes **~210 SASS instructions for just 8 `IDP` (DP4A) instructions** per thread iteration:
- **61 `LOP3`**, **44 `IMAD`**, **31 `IADD3/IADD`**, **25 `LDG`** (including **7× `LDG.E.U16`** from `get_int_b2` on 2-byte-aligned blocks and 8 global LUT `LDG`s), **8 `PRMT`**.
- The primary ALU culprit is Kepler-era SIMD emulation (`__vcmpne4` + `__vsub4`), which expands to ~14 SASS instructions per 4 weights solely to conditionally negate 4 packed bytes.

### 4.2 Zero-Carry Two's-Complement Sign Negation (`fast_apply_signs4_nonzero`)

We inspected every byte across all five `IQ2`/`IQ3` lookup tables in `ggml-common.h`:

| Lookup Table | Shape | Size | Min Byte | Max Byte | Contains `0`? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `iq2xxs_grid` | `256 × 8B` | 2 KB | 8 | 43 | **No** |
| `iq2xs_grid` | `512 × 8B` | 4 KB | 8 | 43 | **No** |
| `iq2s_grid` | `1024 × 8B` | 8 KB | 8 | 43 | **No** |
| `iq3xxs_grid` | `256 × 4B` | 1 KB | 4 | 62 | **No** |
| `iq3s_grid` | `512 × 4B` | 2 KB | 1 | 15 | **No** |

**Proposition 1 (Zero-Carry Bytewise Negation).** Let $g = (g_3, g_2, g_1, g_0)$ be four unsigned bytes packed into a `uint32_t` with $1 \le g_k \le 127$ for all $k \in \{0,1,2,3\}$, and let $s \in [0, 15]$ be a 4-bit sign mask. Define:
$$\text{ones} = (s \times \texttt{0x00204081u}) \ \& \ \texttt{0x01010101u}, \qquad y = (g \oplus (\text{ones} \times \texttt{0xFFu})) + \text{ones}.$$
Then each byte $y_k$ of $y$ equals $-g_k \pmod{256}$ if bit $k$ of $s$ is 1, and $g_k$ otherwise, with **zero inter-byte carry**.

*Proof.* First, for $s = \sum_{k=0}^3 s_k 2^k$ ($s_k \in \{0,1\}$), multiplying $s$ by $\texttt{0x00204081} = 1 + 2^7 + 2^{14} + 2^{21}$ places $s_k$ at bit $8k$ without carry into bit $8k$ (maximum partial byte sums are `0x8F`, `0xC7`, `0xE3`, `0x01`), so byte $k$ of $\text{ones}$ is exactly $s_k$. Second, when $s_k = 0$, $(g_k \oplus 0) + 0 = g_k \le 127$ (no carry). When $s_k = 1$, $(g_k \oplus \texttt{0xFF}) + 1 = (255 - g_k) + 1 = 256 - g_k$. Because $g_k \ge 1$, $256 - g_k \le 255 < 256$, so the addition **never generates a carry into byte $k+1$**. $\blacksquare$

This reduces per-4-weight sign application from ~14 instructions to 5 instructions across all five `IQ2/IQ3` formats (`quantize-unpack.cuh`, `vecdotq.cuh`), verified **bit-exact** (`max_err = 0.00e+00`).

### 4.3 Aligned 32-Bit Funnelshift Loads (`load_u32x2_b2`)

Quantized blocks such as `block_iq3_xxs` (98 B), `block_iq3_s` (110 B), `block_iq2_xs` (74 B), and `block_q3_K` (110 B) are 2-byte aligned (`sizeof % 4 == 2`), forcing `get_int_b2` to emit two `LDG.E.U16` loads + shifts per 32-bit word (4× `LDG.E.U16` per 8 bytes). When `[ptr - 2, ptr + 9]` is provably within block bounds, `load_u32x2_b2` aligns down to 4 bytes, issues at most 3× `LDG.E.U32`, and extracts both 32-bit words via `__funnelshift_r(a, b, 16)` and `__funnelshift_r(b, c, 16)`.

**Strict Bounds Audit:**
- `block_iq3_xxs->qs` (`uint8_t[96]`, bytes `2..97`, `iqs ∈ {0,2..14}`): `4*iqs ∈ [0, 56]` -> reads inside `[0..67] < 98` (safe).
- `block_iq3_s->qs` (`uint8_t[64]`, bytes `2..65`, followed by `qh/signs/scales` up to byte 110): reads inside `[0..67] < 110` (safe).
- `block_iq2_xs->qs` (`uint16_t[32]`, bytes `2..65`, followed by `scales[8]` up to byte 74): must cast `(const uint8_t *) bq2->qs + 4*iqs` -> reads inside `[0..67] < 74` (safe).
- `block_q3_K->hmask` (`0..31`), `qs` (`32..95`), `scales[0..7]` (`96..103`): all safely `< 110` (`scales[8..11]` keeps `get_int_b2` because `d` ends at byte 110).
- `block_iq2_xxs->qs`: omitted because byte 65 is the final byte of the 66-byte struct.

### 4.4 Single-DP4A `Q3_K` Unpacking (`16 → 8` DP4A)

Stock `vec_dot_q3_K_q8_1_impl_mmvq` computes `(vil | vih) - 4` for 3-bit signed weights (`vil ∈ [0, 3]`, `vih ∈ {0, 4}`) using **two** `DP4A` instructions: one with `vil | vih` and a second with constant `0xFCFCFCFC` (`-4`). Instead, we pack the signed two's-complement byte directly in one `LOP3` + one `IMAD`:
$$\text{neg\_mask} = \big((\sim(\text{vh}_j \gg i)) \ \& \ \texttt{0x01010101u}\big) \times \texttt{0xFCu}, \qquad q_3 = \text{vil} \mid \text{neg\_mask}.$$
Since each byte of the masked inverted high-bit vector is in $\{0, 1\}$ and $1 \times 252 < 256$, multiplication by `0xFC` has zero inter-byte carry: when `hbit = 0`, `vil | 0xFC ∈ {0xFC..0xFF} = {-4..-1}`; when `hbit = 1`, `vil | 0x00 ∈ {0..3}`. This **halves `Q3_K` DP4A count from 16 to 8** with bit-exact results.

### 4.5 Static `__shared__` LUT Caching (`LDS`) & `MMVQ_PARAMETERS_BLACKWELL`

In `mmvq.cu`, we introduce a dedicated `MMVQ_PARAMETERS_BLACKWELL` (`GGML_CUDA_CC_BLACKWELL == 1200`) configuration:
- **Cooperative `__shared__` LUT (`s_iq3_lut`):** For `ncols_dst == 1`, each 128-thread CTA cooperatively loads `iq3xxs_grid` (1 KB, 2 loads/thread) or `iq3s_grid` (2 KB, 4 loads/thread) into static `__shared__` memory before the K-loop. The `__shared__` pointer is passed statically to `vec_dot_iq3_*_q8_1_lut` (no runtime ternary with global pointers), ensuring `nvcc` emits direct `LDS` instructions instead of generic `LD`.
- **Blackwell Scheduling:** `small_k = false` (avoiding `rpb = 4` occupancy collapse on `K = 4096`) and `rows_per_block = 2` for `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` (amortizing the 1–2 KB SMEM LUT setup and `src1_q8_1` loads across two rows while preserving 32–40 warps/SM).

### 4.6 52/52-Layer Mixed-Precision Fused FFN (`up + gate + SwiGLU`) & Dual-Output `attn_q + attn_gate`

**Unifying Invariant:** Across all 11 GSQ-RCO FFN quantization types (`Q2_0`, `Q2_K`, `Q3_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`), a 256-element superblock maps onto **exactly 8 consecutive threads (`lane8 = tid & 7`)** consuming the same 8 `block_q8_1` activation blocks (`&y[kbx * 8]`):
- The ten `qk = 256` formats satisfy `qi / vdr == 8` with `iqs = vdr * lane8`.
- The 64-element `Q2_0` format maps 4 blocks per 256-element superblock via `kbx_blk = row * stride + kbx * 4 + (lane8 >> 1)`, `iqs = lane8 & 1`, and `y_ptr = y_sb + (lane8 & ~1)`, so `y_ptr + iqs == y_sb + lane8` aligns identically with every other format.

**Design (`mmvq-mixed.cu/.cuh`, `fusion.cu`, `mmvq.cu`):**
1. **Canonicalized Pair Ordering (`type_a <= type_b`):** Swapping `(vx_a, vx_b)` on the host when `ord(up) > ord(gate)` and passing a single epilogue boolean `a_is_gate` halves template instantiations (`11 × 12 / 2 = 66` slim `ncols_dst = 1` kernels, compiling in ~15 seconds). When `type_a == type_b`, both projections share one static `__shared__` LUT; when `type_a != type_b`, each `IQ3_*` matrix gets its own static `__shared__` LUT (max 3 KB for `IQ3_XXS + IQ3_S`).
2. **4-Warp Cooperative `rpb = 2` with Sequential Two-K-Loop Register Isolation:** Running Loop 1 (`vx_a`, 2 rows) followed by Loop 2 (`vx_b`, 2 rows) instead of interleaving both unpackers in one K-loop reduces register pressure from **80–96 regs down to 56–64 regs** (`LOCAL: 0`, 8–9 CTAs/SM = 32–36 warps/SM), prevents DRAM row-buffer thrashing between two tensors ~50 MB apart, and keeps the 7.5 KB `src1_q8_1` vector 100% resident in L1 cache across both loops.
3. **Dual-Output Mode (`attn_q + attn_gate`):** Passing an optional `dst_b` pointer reuses the exact same 66 kernels inside `ggml_cuda_mul_mat_vec_q_group` to fuse same-shape mixed-precision singletons (`attn_q` + `attn_gate`, `6656 × 4096`), eliminating ~45 additional kernel launches per token with zero extra template instantiations.

### 4.7 Fused `unary_mul` + Direct `block_q8_1` Convert Scratch (`unary.cu`, `fusion.cu`)

In gated-attention architectures (Muse Glimmer, Qwen3-Next, AFMoE), every layer computes `attn_gated = sigmoid(attn_gate) * attn_out` (`FUSE:UNARY+1`, 4096 FP32 elements) immediately before `attn_output` (`4096 × 6656`). Extending `ggml_cuda_convert_add_scratch` to register `{GGML_OP_UNARY, GGML_OP_MUL}` producers and adding a 25-line `unary_gated_q8_1_kernel` writes both FP32 `dst` and bit-exact `block_q8_1` scratch rows (using warp-32 `warp_reduce_max<32>` + `warp_reduce_sum<32>`) in a single pass, eliminating all **52 `quantize_row_q8_1_cuda` launches** before `attn_output` (~20% faster `attn_output`).

---

## 5. Experimental Evaluation

### 5.1 Cold-VRAM Isolated Kernel Microbenchmarks (~350 MB Ring = 7× L2)

To eliminate L2 cache artifacts (a single 50 MB matrix fits inside the RTX 5070 Ti's 48 MB L2 and yields misleading >1200 GB/s numbers), `benchmarks/bench_iq_cold.cu` cycles over a ~350 MB ring of distinct matrices:

| Quant Type & Shape | Stock Reference | Optimized (Zero-Carry + Funnelshift + SMEM LUT) | Speedup |
| :--- | ---: | ---: | ---: |
| `IQ3_XXS [6656 × 19968]` | 74.2 µs (687.2 GB/s) | **63.9 µs (797.1 GB/s)** (`rpb=2`, 1 KB SMEM) | **+16.0%** |
| `IQ3_S [6656 × 19968]` | 85.0 µs (672.9 GB/s) | **72.1 µs (793.5 GB/s)** (`rpb=1`, 2 KB SMEM) | **+17.9%** |
| `IQ2_S [6656 × 19968]` | 63.9 µs (668.0 GB/s) | **53.5 µs (798.0 GB/s)** (`rpb=2`, no SMEM) | **+19.4%** |
| `IQ3_S [4096 × 6656]` | 18.8 µs (625.6 GB/s) | **17.4 µs (675.3 GB/s)** (`small_k=false`) | **+8.0%** |
| `IQ4_XS [6656 × 202048]` (LM Head) | 867.4 µs (824.6 GB/s) | **845.8 µs (845.6 GB/s)** (`rpb=2`) | **+2.5%** |

All optimized microkernels verified **`max_abs_err = 0.00e+00`** against stock reference outputs.

### 5.2 End-to-End 30B Optimization Progression (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

Measured on RTX 5070 Ti 16 GB (Driver 610.88 / CUDA 13.3 runtime, CUDA Toolkit 13.0.88, Ryzen 7 7800X3D, Windows 11, `-ngl 99 -fa 1 -ctk f8_e4m3 -ctv f8_e4m3`):

| Stage | Idle `tg128` (tok/s) | Latency (ms/tok) | Gain vs Stock `sm_120` | % of Physical Ceiling (74.4) |
| :--- | ---: | ---: | ---: | ---: |
| 0. Stock Prebuilt Binary (CUDA 12.4, `sm_90` PTX) | 61.80 | 16.18 | −5.5% | 83.1% |
| 1. Native `sm_120a` Build (CUDA 13.0 + AVX-512) | 65.40 ± 0.44 | 15.29 | baseline | 87.9% |
| 2. + Zero-carry IQ2/IQ3 + Funnelshift + SMEM LUT (`rpb=2` IQ2/IQ3_XXS/IQ4_XS) | 68.61 ± 0.75 | 14.58 | +4.9% | 92.2% |
| 3. + `small_k = false` on `MMVQ_PARAMETERS_BLACKWELL` | 69.05 ± 0.13 | 14.48 | +5.6% | 92.8% |
| 4. + `IQ3_S` `rpb = 2` (amortizes 2 KB SMEM LUT across 2 rows) | 69.56 ± 0.03 | 14.38 | +6.4% | 93.5% |
| 5. + 52/52 Mixed Fused `FFN_UP+GATE+SwiGLU` (B2, `≤64` regs, **755 GB/s avg**) | 70.77 ± 0.05 | 14.13 | +8.2% | 95.1% |
| 6. + `unary_mul` Q8_1 scratch + Dual `attn_q+gate` + `Q3_K` Single-DP4A | **70.83 ± 0.36** | **14.12** | **+8.3% (+14.6% vs Stage 0)** | **95.2%** |

*Back-to-back live `llama-server` validation (`--spec-type ngram-mod`, under active desktop load):*
- Fresh 160-token coding prompt (`temp=0`): Stock `sm_120` **56.66 tok/s** → Custom Blackwell **63.73 tok/s** (**+12.5%**).
- 200-token code-editing regeneration (`ngram-mod`): Stock `sm_120` **167.81 tok/s** → Custom Blackwell **176.35 tok/s** (**+5.1%**, identical `145/242` draft acceptance).
- Per-op async GPU profile (`GGML_CUDA_OP_PROF=1`, non-graph): total GPU op sum dropped from **21.29 ms → 19.13 ms/tok** (`attn_output` +20%, `attn_q+gate` +20%, `Q3_K` `19968×6656` 733 → 750 GB/s).

### 5.3 Rigorous Zero-Degradation Verification (and Catching a Real Bug)

Using `benchmarks/verify_equivalence.py`, we evaluated perplexity under both `-b 1 -ub 1` (forcing every token through our custom decode kernels) and `-b 256 -ub 256` (prefill), plus deterministic greedy (`temp=0, seed=42`) live server generation:

| Verification Test | Stock `sm_120` | Custom Blackwell | Exact Match? |
| :--- | :--- | :--- | :---: |
| Perplexity (`-b 1 -ub 1`, 512 tokens, 100% decode path) | `2.6624 ± 0.34439` (`4.41 s/pass`) | **`2.6624 ± 0.34439`** (`3.90 s/pass`, +13.1%) | **Exact (Δ = 0.0000)** |
| Perplexity (`-b 256 -ub 256`, prefill path) | `2.6546 ± 0.34452` | **`2.6546 ± 0.34452`** | **Exact (Δ = 0.0000)** |
| Live server greedy (`temp=0`, 160 tokens fresh Dijkstra code) | 160 tokens | 160 tokens | **100% char-identical** |
| Live server `ngram-mod` (`temp=0`, 200 tokens C++ edit) | 200 toks (`145/242` acc) | 200 toks (`145/242` acc) | **100% char-identical** |

**Value of `b=1` Perplexity Testing:** Before our final release, our `-b 1` perplexity harness immediately caught a subtle bug (`PPL = 16.5450`) that did not crash or affect `b=256` (`2.6546`): `block_iq2_xs::qs` is declared as `uint16_t[32]` rather than `uint8_t[64]`, so `bq2->qs + 4*iqs` advanced by `8*iqs` bytes instead of `4*iqs` bytes. Casting `(const uint8_t *) bq2->qs + 4*iqs` restored exact `2.6624` parity and 100% character-identical generation.

---

## 6. Negative Results & Blackwell `sm_120` Hardware Lessons

Every optimization was empirically ablated on the full 30B model; six plausible ideas **regressed** and were discarded:

| Experiment | Measured Impact | Root Cause on RTX 5070 Ti (`sm_120a`) |
| :--- | :--- | :--- |
| Runtime ternary `use_smem ? s_lut : g_lut` | **−2.09 tok/s** (`68.61 → 66.52`) | Forces `nvcc` to emit generic `LD` instead of direct `LDS` |
| Disabling SMEM LUT (`use_smem_iq3_lut = false`) | **−1.43 tok/s** (`69.05 → 67.62`) | Proves static SMEM LUT (`LDS`) removes L1 cache contention & jitter (`±0.13` vs `±1.08`) |
| `IQ2_S` 8 KB SMEM LUT | **−23.5%** (`53.5 → 66.1 µs`) | Cooperative copy of 8 KB per CTA exceeds L1 hit savings |
| `small_k = true` (`rpb = 4`) on `K = 4096` (`IQ3_S`) | **−51%** (`17.4 → 26.3 µs`) | Register pressure doubles; occupancy collapses on Blackwell |
| `prefetch.global.L2` (cache-line aligned) | **−0.86 tok/s** (`69.05 → 68.19`) | Extra prefetch instructions compete with GDDR7 load issue slots |
| Coarse 32-row/CTA mixed FFN (624 CTAs, interleaved K-loop) | **−3.33 tok/s** (`70.77 → 67.44`) | `80–96` regs -> 2–3 CTAs/SM -> severe tail-wave imbalance on 70 SMs + DRAM bank thrashing |
| 1-warp/row 4-row/CTA mixed FFN (sequential K-loops, 52 regs) | **−2.28 tok/s** (`70.77 → 68.49`) | Narrower 4-block/iter warp bursts yield lower GDDR7 row coalescing than 4-warp cooperative 16-block bursts |
| 4-row/CTA 2×2-pass cooperative mixed FFN (`rpb = 4`) | **−2.45 tok/s** (`70.77 → 68.32`) | Extra `__syncthreads()` and loop overhead outweigh halving SMEM LUT copies |

---

## 7. Generalizability & Limitations

- **Models that benefit automatically:** Any GGUF model loaded via our `ggml-cuda.dll` using `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, or `Q3_K` weights; any **dense mixed-precision model** (GSQ-RCO, Unsloth Dynamic, imatrix mixes) with `ne00 % 256 == 0`; and any **gated-attention model** (`sigmoid/silu/softplus * x` feeding `attn_output`).
- **Limited/unchanged scope:** Pure `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `BF16`, or `NVFP4/MXFP4` models fall through cleanly to stock paths without degradation. MoE (`MUL_MAT_ID`) models benefit from the `vecdotq.cuh` `IQ2/IQ3/Q3_K` upgrades, while `mmvq-mixed` targets dense `MUL_MAT` layers.
- **Hardware scope:** Prebuilt release DLL targets Blackwell (`sm_120a`: RTX 5070 / 5070 Ti / 5080 / 5090); the source patch (`patches/blackwell-sm120-iq-fused.patch`) applies cleanly to `llama.cpp` (`9835ebd`) and can be compiled for Volta+ NVIDIA GPUs.

---

## 8. Conclusion & Reproducibility

By measuring the real GDDR7 bandwidth ceiling (807.9 GB/s) and attacking instruction overhead, L1 LUT contention, and heterogeneous GSQ-RCO fusion gaps directly at the CUDA/SASS level, we push a 30B mixed-precision LLM with 128K context on a consumer RTX 5070 Ti to **70.83 tok/s** (~95% of physical silicon bandwidth) and **176.35 tok/s** under `ngram-mod` code editing — with **0.0000 perplexity change** and **100% bit-identical outputs**. All patches, microbenchmarks, build scripts, verification harnesses, and launch configurations are open-sourced under the MIT license.
