@echo off
rem VLLM ON AMD - the one-press build. This file relaunches itself
rem under cmd /k, so the window CANNOT close on its own - pass,
rem fail, or crash, it stays open until closed by hand. That is
rem the autoclose mend: the first mend only added a pause at the
rem end, and a script that dies before the end never reaches it.
if not defined VLLM_APP_HELD (
    set "VLLM_APP_HELD=1"
    cmd /k ""%~f0" %*"
    exit /b
)
setlocal
rem The build stands the whole road in the folder this file sits
rem in (that folder IS the seat - nothing is written anywhere
rem else): the KTransformers brick (TheRock torch, ROCm 10.0.0
rem with devel), vLLM 0.34.0 --no-deps plus its full dependency
rem walk, the house shims (amdsmi, uvloop), triton for Windows,
rem the pure-torch _C fallbacks, the seat sitecustomize, and
rem every brick mend, in the order the stones proved them.
rem Finishes with the engine self-knock; its lines land in the
rem seat's PROOF.txt. Safe to re-run: every step skips or stands
rem on work already done, and the mends are idempotent.
rem The install steps print LIVE in this window (uv shows its own
rem progress); the report still gets the markers and proof lines.
rem
rem The GFX target defaults to gfx1030 (the RX 6800, the proven
rem card). To build for another target, set VLLM_GFX_TARGET before
rem running, or answer the choice line below.
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "VENV=%ROOT%\.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "SP=%VENV%\Lib\site-packages"
set "REPORT=%ROOT%\build-report.txt"
set "HF_HOME=%ROOT%\hf-cache"
set "VLLM_ENABLE_V1_MULTIPROCESSING=0"

rem The report opens FIRST, before anything can die: if a run
rem leaves no report at all, this file never started.
echo VLLM ON AMD - BUILD - %DATE% %TIME% > "%REPORT%"
echo Seat: %ROOT% >> "%REPORT%"

if defined VLLM_GFX_TARGET set "GFX=%VLLM_GFX_TARGET%"
if not defined GFX set /p "GFX=GFX target for the brick [gfx1030 - press Enter for the proven card]: "
if not defined GFX set "GFX=gfx1030"
echo GFX target: %GFX% >> "%REPORT%"
echo GFX target: %GFX%

rem --- finding uv: the road the stones walked, widened to any desk.
rem Env first, then PATH, then the spots uv and python live in.
if defined KT_UV set "UV=%KT_UV%"
if not defined UV for /f "delims=" %%U in ('where uv 2^>nul') do if not defined UV set "UV=%%U"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-*-64") do if not defined UV if exist "%%D\Scripts\uv.exe" set "UV=%%D\Scripts\uv.exe"
if not defined UV for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if not defined UV if exist "%%D\Scripts\uv.exe" set "UV=%%D\Scripts\uv.exe"
if not defined UV (
    where py >nul 2>&1
    if not errorlevel 1 (
        echo uv not found - asking python to fetch it...
        py -m pip install --user uv >nul 2>&1
        for /d %%D in ("%APPDATA%\Python\Python3*") do if not defined UV if exist "%%D\Scripts\uv.exe" set "UV=%%D\Scripts\uv.exe"
    )
)
if not defined UV (
    echo.
    echo BUILD STOPPED: uv was not found on this machine, and the
    echo python fallback could not fetch it. The build needs uv -
    echo install it from astral - docs.astral.sh/uv - or set KT_UV
    echo to the full path of uv.exe, then run this file again.
    echo BUILD STOPPED: uv not found >> "%REPORT%"
    goto :done
)
echo uv: %UV% >> "%REPORT%"
echo uv: %UV%

echo.
echo [1/9] The seat's venv - python 3.12
if exist "%VPY%" (
    echo venv already stands, skipping its making.
    echo venv: already stands >> "%REPORT%"
) else (
    "%UV%" venv --python 3.12 "%VENV%"
    echo venv: made fresh >> "%REPORT%"
)

echo.
echo [2/9] The KT brick - TheRock torch + ROCm 10.0.0 devel (%GFX%)
echo This is the big download - several GB. uv shows its progress
echo live below; a quiet spell at one package is normal.
echo brick: torch line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" "torch[device-%GFX%]==2.13.0+rocm10.0.0" "torchvision[device-%GFX%]==0.28.0+rocm10.0.0" "torchaudio==2.11.0.2+rocm10.0.0" --index-url https://stable.repo.amd.com/rocm/whl-next/
echo brick: rocm line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" "rocm[libraries,devel,device-%GFX%]==10.0.0" --index-url https://stable.repo.amd.com/rocm/whl-next/
echo brick laid.

echo.
echo [3/9] The foundation proof - torch, HIP, the card
"%VPY%" -c "import torch; print('torch', torch.__version__); print('hip', torch.version.hip); print('gpu available', torch.cuda.is_available()); print('card', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); a=torch.randn((1024,1024), device='cuda'); b=a@a; print('matmul on gpu ok', float(b[0,0]))" >> "%REPORT%" 2>&1
type "%REPORT%" | findstr /C:"torch" /C:"hip" /C:"gpu available" /C:"card" /C:"matmul"

echo.
echo [4/9] vLLM itself, no deps - the deps walk is its own step
echo vllm: install line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" --no-deps "vllm==0.34.0"
echo vllm install step done.

echo.
echo [5/9] The dependency walk - vLLM 0.34.0's own list, torch left to the brick
echo deps: walk line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" regex cachetools psutil sentencepiece numpy "requests>=2.33.0" tqdm blake3 py-cpuinfo "transformers>=5.16.1,<5.23.0" "huggingface_hub>=2.0.0" "tokenizers>=0.23.3" "safetensors>=0.6.2" "fastapi[standard]>=0.133.0,<0.137.0" "aiohttp>=3.14.4" "openai>=2.25.0" "pydantic>=2.12.0" "orjson>=3.11.6" prometheus_client "pillow>=13.0.0" prometheus-fastapi-instrumentator "tiktoken>=0.6.0" "lm-format-enforcer==0.11.3" "outlines_core==0.2.14" "lark==1.2.2" "xgrammar==0.2.8" typing_extensions filelock partial-json-parser jsonschema "pyzmq>=25.0.0" msgspec "mistral_common[image]>=1.13.0" opencv-python-headless pyyaml einops "compressed-tensors==0.17.0" "depyf==0.20.0" cloudpickle watchfiles "llguidance>=1.7.0,<1.8.0"
echo dependency walk done.

echo.
echo [6/9] The rest of the walk - the safe set, then the risky set
echo deps: safe set line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" "protobuf!=6.30.*,!=6.31.*,!=6.32.*,!=6.33.0.*,!=6.33.1.*,!=6.33.2.*,!=6.33.3.*,!=6.33.4.*,>=5.29.6" python-json-logger pybase64 cbor2 ijson setproctitle "oss-harmony>=0.0.11" "anthropic>=0.71.0" "model-hosting-container-standards>=0.1.14,<1.0.0" "mcp>=2.2.0,<3.0.0" "opentelemetry-sdk>=1.45.1" "opentelemetry-api>=1.45.1" "opentelemetry-exporter-otlp>=1.45.1" "opentelemetry-semantic-conventions-ai>=0.4.1" "numba==0.65.0" ninja "setuptools>=78.1.1,<81.0.0"
echo safe set done.
echo deps: risky set line >> "%REPORT%"
"%UV%" pip install --python "%VPY%" torchcodec fastsafetensors instanttensor
echo risky set attempted (allowed to fail, as in stone three).

echo.
echo [7/9] The house pieces - amdsmi and uvloop shims, triton, tornado
echo house: shim and triton lines >> "%REPORT%"
"%UV%" pip install --python "%VPY%" --reinstall "%ROOT%\amdsmi-shim"
"%UV%" pip install --python "%VPY%" --reinstall "%ROOT%\uvloop-shim"
"%UV%" pip install --python "%VPY%" "triton-windows==3.6.0.post26"
"%UV%" pip install --python "%VPY%" "tornado>=6.1"
"%VPY%" -c "import amdsmi; print('asic:', amdsmi.amdsmi_get_gpu_asic_info(0)); print('vram bytes:', amdsmi.amdsmi_get_gpu_memory_total(0, amdsmi.AmdSmiMemoryType.VRAM)); import uvloop, asyncio; print('uvloop run:', uvloop.run(asyncio.sleep(0, result='LOOP OK'))); import tornado; print('tornado:', tornado.version)" >> "%REPORT%" 2>&1
type "%REPORT%" | findstr /C:"asic" /C:"vram bytes" /C:"LOOP OK" /C:"tornado:"

echo.
echo [8/9] The fallbacks, the seat hook, and every brick mend
copy /Y "%ROOT%\vllm_c_fallbacks.py" "%SP%\vllm_c_fallbacks.py" >> "%REPORT%" 2>&1
copy /Y "%ROOT%\sitecustomize.py" "%SP%\sitecustomize.py" >> "%REPORT%" 2>&1
"%VPY%" -c "import vllm_c_fallbacks as f; print('registered:', f.REGISTERED)" >> "%REPORT%" 2>&1
"%VPY%" "%ROOT%\vllm-brick-mend.py" >> "%REPORT%" 2>&1
type "%REPORT%" | findstr /C:"registered" /C:"BRICK MEND"

echo.
echo [9/9] The self-knock - platform, then a tiny engine, whole
echo The knock takes a minute or two - the engine builds itself
echo before it answers. Its lines land in PROOF.txt.
echo. >> "%ROOT%\PROOF.txt"
echo --- build knock, %DATE% %TIME%, gfx %GFX% --- >> "%ROOT%\PROOF.txt"
"%VPY%" "%ROOT%\knock.py" >> "%ROOT%\PROOF.txt" 2>&1
findstr /C:"VLLM APP ENGINE OK" "%ROOT%\PROOF.txt" >nul
if errorlevel 1 (
    echo VLLM BUILD: KNOCK FAILED - the whole error is in PROOF.txt >> "%REPORT%"
    echo The knock failed. The whole error is in PROOF.txt, beside this file.
) else (
    echo VLLM BUILD OK >> "%REPORT%"
    echo The knock answered: VLLM APP ENGINE OK - the lines are in PROOF.txt.
    echo Serve it with the vllm serve command in the README.
)

:done
echo.
echo DONE. The build report is at:
echo %REPORT%
echo This window stays open - close it with the X when done.
endlocal
