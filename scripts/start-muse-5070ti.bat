@echo off
setlocal
REM RTX 5070 Ti 16 GB optimal v4.0 launcher for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS
REM - Hybrid SWA-F16 KV Cache (LLAMA_KV_SWA_F16=1): 39 sliding-window layers in lossless F16,
REM   13 global layers in Hadamard-rotated Q8_0 (or Q4_0 for 256K context)
REM - Blackwell sm_120a Native In-Tile Dequant Tensor Core MMA FlashAttention (0 temp F16 VRAM)
REM - DFlash-2 block-diffusion speculative decoding (--spec-type draft-dflash, n_max=15, p_min=0.50)
REM   with automatic fallback to zero-VRAM ngram-mod if the draft model is not found.

set "BIN_DIR=%~1"
set "MODEL=%~2"
set "DRAFT=%~3"
if "%BIN_DIR%"=="" set "BIN_DIR=%CD%\bin-sm120"
if "%MODEL%"=="" set "MODEL=%CD%\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
if "%DRAFT%"=="" set "DRAFT=%CD%\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"

set LLAMA_KV_SWA_F16=1

if exist "%DRAFT%" (
  echo [start-muse-5070ti] Launching v4.0 ^(Q8_0 Global + F16 SWA + Native MMA + DFlash-2 p_min=0.50, 128K -np 2^)...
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
    --spec-type draft-dflash ^
    --spec-draft-n-max 15 ^
    --spec-draft-p-min 0.50 ^
    --fit on --fit-target 1024 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
) else (
  echo [start-muse-5070ti] Draft model not found; launching v4.0 with zero-VRAM ngram-mod...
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
