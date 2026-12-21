@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer was not found.
  echo Install Python from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
py -3 -c "import streamlit, onnx, onnxruntime, tradeguard" >nul 2>nul
if errorlevel 1 (
  echo Installing TradeGuard Studio. This is needed only on first run.
  py -3 -m pip install -e ".[studio,onnx]"
  if errorlevel 1 (
    echo Installation failed. Check Python and internet access.
    pause
    exit /b 1
  )
)
echo Opening TradeGuard Studio in your browser...
py -3 -m streamlit run src/tradeguard/studio.py
if errorlevel 1 pause
endlocal
