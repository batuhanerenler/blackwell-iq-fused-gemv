@echo off
setlocal
REM RTX 5070 Ti 16 GB optimal v5.2 launcher for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS
REM - 57/57 Fused gate+up+SwiGLU Blackwell sm_120a INT8 Tensor Core mmq-few (ncg=2, b=9..16) + 100% mmq-few (b=5..32)
REM - Multi-Shape CUDA Graph Cache (32 shape slots, zero DFlash-2 warmup-reset thrashing)
REM - Upstream #36248 speculative yield-worker fix, #36325 FA FP16 overflow guard & #36012 RoPE K-shift fix
REM - Hybrid SWA-F16 KV Cache (LLAMA_KV_SWA_F16=1): 39 SWA layers in lossless F16, 13 global in Q8_0 (or Q4_0 for 256K)
REM - Blackwell Native In-Tile Dequant Tensor Core MMA FlashAttention (0 temp F16 VRAM)
REM - Tile-Aligned Cascade Speculation: zero-VRAM CPU ngram-mod (n_max=63 -> b=64 tile alignment) -> GPU DFlash-2 (p_min=0.50)

set "BIN_DIR=%~1"
set "MODEL=%~2"
set "DRAFT=%~3"
if "%BIN_DIR%"=="" set "BIN_DIR=%CD%\bin-sm120"
if "%MODEL%"=="" set "MODEL=%CD%\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
if "%DRAFT%"=="" set "DRAFT=%CD%\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"

set LLAMA_KV_SWA_F16=1

if exist "%DRAFT%" (
  echo [start-muse-5070ti] Launching v5.2 ^(57/57 Fused MMQ-Few + Multi-Shape CUDA Graph + Yield-Fix + Q8_0/SWA-F16 + Cascade ngram63/DFlash-2, 128K -np 2^)...
  "%BIN_DIR%\llama-server.exe" ^
    -m "%MODEL%" ^
    --alias "Muse-Glimmer-1.5-30B" ^
    --host 127.0.0.1 ^
    --port 8081 ^
    -c 131072 ^
    -np 2 ^
    --kv-unified ^
    -ngl 99 ^
    -fa on ^
    -ctk q8_0 ^
    -ctv q8_0 ^
    -md "%DRAFT%" ^
    -ngld 99 ^
    -ctkd f16 ^
    -ctvd f16 ^
    --spec-type ngram-mod,draft-dflash2 ^
    --spec-draft-n-max 15 ^
    --spec-draft-p-min 0.50 ^
    --spec-ngram-mod-n-match 16 ^
    --spec-ngram-mod-n-min 10 ^
    --spec-ngram-mod-n-max 63 ^
    --fit on --fit-target 1024 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
) else (
  echo [start-muse-5070ti] Draft model not found; launching v5.2 with zero-VRAM ngram-mod...
  "%BIN_DIR%\llama-server.exe" ^
    -m "%MODEL%" ^
    --alias "Muse-Glimmer-1.5-30B" ^
    --host 127.0.0.1 ^
    --port 8081 ^
    -c 131072 ^
    -np 2 ^
    --kv-unified ^
    -ngl 99 ^
    -fa on ^
    -ctk q8_0 ^
    -ctv q8_0 ^
    --spec-type ngram-mod ^
    --fit on --fit-target 1024 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
)
endlocal
