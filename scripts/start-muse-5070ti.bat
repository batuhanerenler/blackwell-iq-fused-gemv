@echo off
setlocal
REM RTX 5070 Ti 16 GB optimal v3.0 launcher for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS
REM - 128K unified context (-c 131072 -np 2 --kv-unified) in FP8 KV cache (-ctk/-ctv f8_e4m3)
REM - FlashAttention enabled (-fa on)
REM - DFlash-2 block-diffusion speculative decoding (--spec-type draft-dflash, n_max=15, p_min=0.50)
REM   when dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf is present (~15.1 GiB VRAM, 95-342 tok/s);
REM   falls back automatically to zero-VRAM ngram-mod if the draft model is not found.

set "BIN_DIR=%~1"
set "MODEL=%~2"
set "DRAFT=%~3"
if "%BIN_DIR%"=="" set "BIN_DIR=%CD%\bin-sm120"
if "%MODEL%"=="" set "MODEL=%CD%\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
if "%DRAFT%"=="" set "DRAFT=%CD%\models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"

if exist "%DRAFT%" (
  echo [start-muse-5070ti] Launching v3.0 with DFlash-2 ^(p_min=0.50, 128K, -np 2^)...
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
    -ctk f8_e4m3 ^
    -ctv f8_e4m3 ^
    -md "%DRAFT%" ^
    -ngld 99 ^
    -ctkd f16 ^
    -ctvd f16 ^
    --spec-type draft-dflash ^
    --spec-draft-n-max 15 ^
    --spec-draft-p-min 0.50 ^
    --fit on --fit-target 512 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
) else (
  echo [start-muse-5070ti] Draft model not found; falling back to zero-VRAM ngram-mod...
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
    -ctk f8_e4m3 ^
    -ctv f8_e4m3 ^
    --spec-type ngram-mod ^
    --fit on --fit-target 512 ^
    --jinja ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64
)
endlocal
