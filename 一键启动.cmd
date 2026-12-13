@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "app_python=runtime\python.exe"
if exist "%app_python%" goto run
set "app_python=.venv\Scripts\python.exe"
if exist "%app_python%" goto run
set "app_python=python"
python -B -c "import tkinter, cv2, numpy, onnxruntime, google.protobuf.runtime_version" >nul 2>&1
if not errorlevel 1 goto run
echo Download the Windows portable ZIP, extract all files, and run this launcher again.
echo https://github.com/zhD1dqz/MR-Glasses/releases/latest
echo For the source version, see README.md for Python setup.
set "result=1"
goto finish

:run
"%app_python%" -B "preview\airmouse.py" %*
set "result=%errorlevel%"

:finish
popd
if not "%result%"=="0" pause
exit /b %result%
