@echo off
setlocal
REM RTX 5070 Ti 16 GB optimal v5.1 launcher for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS
REM - 100% Blackwell sm_120a INT8 Tensor Core mmq-few (all 13 formats incl. Q2_K/Q2_0/IQ1_S/IQ1_M/IQ4_XS, b=5..32)
REM - Multi-Shape CUDA Graph Cache (32 shape slots, zero DFlash-2 warmup-reset thrashing)
REM - Upstream #36325 FlashAttention FP16 overflow guard & #36012 RoPE K-shift fix
REM - Hybrid SWA-F16 KV Cache (LLAMA_KV_SWA_F16=1): 39 SWA layers in lossless F16, 13 global in Q8_0 (or Q4_0 for 256K)
REM - Blackwell Native In-Tile Dequant Tensor Core MMA FlashAttention (0 temp F16 VRAM)
REM - Cascade Speculative Decoding: zero-VRAM CPU ngram-mod (up to 48 tokens/step on edits) -> GPU DFlash-2 (p_min=0.50)

set "BIN_DIR=%~1"
set "MODEL=%~2"
set "DRAFT=%~3"
if "%BIN_DIR%"=="" set "BIN_DIR=%CD%\bin-sm120"
if "%MODEL%"=="" set "MODEL=%CD%\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
if "%DRAFT%"=="" set "DRAFT=%CD%\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"

set LLAMA_KV_SWA_F16=1

if exist "%DRAFT%" (
  echo [start-muse-5070ti] Launching v5.1 ^(100%% Tensor Core mmq-few b=5..32 + Multi-Shape CUDA Graph + Q8_0/SWA-F16 + Cascade ngram-mod/DFlash-2, 128K -np 2^)...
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
    --spec-ngram-mod-n-max 48 ^
    --fit on --fit-target 1024 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
) else (
  echo [start-muse-5070ti] Draft model not found; launching v5.1 with zero-VRAM ngram-mod...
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
