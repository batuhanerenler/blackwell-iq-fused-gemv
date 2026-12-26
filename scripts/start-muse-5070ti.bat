@echo off
setlocal
REM RTX 5070 Ti 16 GB optimal launcher for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS
REM - 128K unified context (-c 131072 -np 2 --kv-unified) in FP8 KV cache (-ctk/-ctv f8_e4m3)
REM - FlashAttention enabled (-fa on)
REM - Zero-VRAM speculative decoding (--spec-type ngram-mod) for 2-3x faster code edits

set "BIN_DIR=%~1"
set "MODEL=%~2"
if "%BIN_DIR%"=="" set "BIN_DIR=%CD%\bin-sm120"
if "%MODEL%"=="" set "MODEL=%CD%\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"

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
  --jinja ^
  --reasoning-format deepseek ^
  --temp 1.0 ^
  --top-p 0.95 ^
  --top-k 64
endlocal
