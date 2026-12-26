@echo off
setlocal
if "%HIP_SDK%"=="" set "HIP_SDK=%HIP_PATH%"
if "%HIP_SDK%"=="" (
  echo Set HIP_SDK to the folder that holds include\hip\hip_runtime.h and lib\amdhip64.lib
  exit /b 2
)
if "%HIP_SDK:~-1%"=="\" set "HIP_SDK=%HIP_SDK:~0,-1%"
if "%HIP_ARCHS%"=="" set "HIP_ARCHS=gfx1030 gfx1031 gfx1032"
set "CLANG=%HIP_SDK%\lib\llvm\bin\clang++.exe"
if not exist "%CLANG%" set "CLANG=%HIP_SDK%\bin\clang++.exe"
if not exist "%CLANG%" (
  echo No clang++.exe under %HIP_SDK%
  exit /b 2
)
set "BITCODE="
if exist "%HIP_SDK%\lib\llvm\amdgcn\bitcode" set BITCODE=--rocm-device-lib-path="%HIP_SDK:\=/%/lib/llvm/amdgcn/bitcode"
if exist "%HIP_SDK%\amdgcn\bitcode" set BITCODE=--rocm-device-lib-path="%HIP_SDK:\=/%/amdgcn/bitcode"
set "TARGETS="
for %%a in (%HIP_ARCHS%) do call set "TARGETS=%%TARGETS%% --offload-arch=%%a"
if not exist "%~dp0bin" mkdir "%~dp0bin"
for %%s in (bench\hostlink_bench p2p\peer_check) do (
  "%CLANG%" -x hip --rocm-path="%HIP_SDK:\=/%" %BITCODE% -O3 -std=c++20 -Wall %TARGETS% -D__HIP_PLATFORM_AMD__=1 -I"%HIP_SDK%\include" "%~dp0%%s.cpp" -o "%~dp0bin\%%~ns.exe" -L"%HIP_SDK%\lib" -lamdhip64 || exit /b 1
  echo built bin\%%~ns.exe
)
