$ErrorActionPreference = "Stop"
python -m pip install --upgrade pip
python -m pip install -e ".[desktop,onnx,test]"
python -m pip install pyinstaller
python -m compileall -q src
python -m pytest -q
python -m PyInstaller --noconfirm --clean --windowed --onedir --name TradeGuardStudio --paths src --collect-all customtkinter --collect-all onnxruntime --collect-all onnx src/tradeguard/desktop.py
