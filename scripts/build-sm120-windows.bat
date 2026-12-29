@echo off
setlocal
REM Build native Blackwell sm_120a llama.cpp with custom IQ/mixed-FFN CUDA kernels (Windows x64)
REM Requirements: Visual Studio 2022 (or Build Tools), CUDA Toolkit 12.8+ / 13.0+, CMake, Ninja, Git

set "LLAMA_DIR=%~1"
if "%LLAMA_DIR%"=="" set "LLAMA_DIR=%CD%\llama.cpp"
set "PATCH_FILE=%~dp0..\patches\blackwell-sm120-iq-fused.patch"
set "BUILD_DIR=%LLAMA_DIR%\build-sm120"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
if errorlevel 1 (
  echo [ERROR] Could not locate Visual Studio 2022 vcvars64.bat
  exit /b 1
)

if not exist "%LLAMA_DIR%\CMakeLists.txt" (
  echo [1/4] Cloning llama.cpp at verified commit 9835ebd...
  git clone https://github.com/ggml-org/llama.cpp.git "%LLAMA_DIR%"
  if errorlevel 1 exit /b 1
  git -C "%LLAMA_DIR%" checkout 9835ebd
  if errorlevel 1 exit /b 1
)

echo [2/4] Applying Blackwell sm_120a custom kernel patch...
git -C "%LLAMA_DIR%" apply --check "%PATCH_FILE%" >nul 2>&1
if not errorlevel 1 (
  git -C "%LLAMA_DIR%" apply "%PATCH_FILE%"
  if errorlevel 1 exit /b 1
) else (
  echo       Patch already applied or tree modified; continuing build.
)

echo [3/4] Configuring CMake (Ninja, sm_120a-real, selective FA quants, AVX-512/native)...
cmake -S "%LLAMA_DIR%" -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_POLICY_DEFAULT_CMP0141=NEW ^
  -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120-real ^
  -DGGML_CUDA_FA_QUANTS="f8_e4m3-f8_e4m3;q8_0-q8_0;f16-f16;q4_0-q4_0;q8_0-q4_0;f16-f8_e4m3;f16-q4_0" ^
  -DGGML_CUDA_F16=ON ^
  -DGGML_NATIVE=ON ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DBUILD_SHARED_LIBS=ON
if errorlevel 1 exit /b 1

echo [4/4] Building llama-server, llama-bench, llama-perplexity...
cmake --build "%BUILD_DIR%" --target llama-server llama-bench llama-perplexity -j %NUMBER_OF_PROCESSORS%
if errorlevel 1 exit /b 1

echo.
echo [DONE] Binaries ready in: %BUILD_DIR%\bin\
endlocal
