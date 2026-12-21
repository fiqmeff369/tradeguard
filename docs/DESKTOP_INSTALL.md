# TradeGuard Studio — Windows desktop app

TradeGuard Studio is a native Windows desktop application. The intended user experience is a normal install-and-launch flow: one installer, a Start Menu shortcut, and a project-first audit screen.

## For users

When a verified installer is available:

1. Download the `TradeGuard-Studio-Windows-Installer` artifact from the latest successful **Windows desktop build** in GitHub Actions, or use the installer attached to a verified GitHub Release.
2. Run `TradeGuard-Setup-0.3.0.exe` and follow the setup screens.
3. Launch **TradeGuard Studio** from the Windows Start Menu.
4. On **Quick Audit**, choose the folder containing your trading project.
5. Review detected files, then click **Run Quick Audit**.
6. Read PASS, WARNING, FAIL and NOT RUN findings. Export the JSON report when needed.

The installer bundles the Python runtime and application dependencies. End users do not need to install Python, open Command Prompt, run pip, or start a browser server.

The first release is not code-signed yet, so Windows may show an unknown-publisher warning. Download only from this repository's official GitHub Actions artifacts or Releases.

## For maintainers

The Windows installer is built by `.github/workflows/desktop-build.yml` on pushes to `main`, on version tags, and on manual dispatch.

The workflow installs desktop and ONNX dependencies, compiles and imports the desktop module, runs tests, packages the GUI with PyInstaller, creates a per-user installer with Inno Setup, and uploads the installer as a 30-day Actions artifact. When triggered by a version tag matching `v*`, it also attaches the installer to a GitHub Release.

To reproduce the build locally on Windows with Python 3.10+ and Inno Setup installed, run:

~~~powershell
.\scripts\build_windows.ps1
~~~

The generated standalone app is in `dist\TradeGuardStudio\`. The installer is in `dist\installer\`.

## Current product scope

- Quick Audit scans a selected project folder and checks supported OHLCV CSV files, explicit MTF availability timestamps, and ONNX graph structure.
- PyTorch checkpoints and NPZ tensor archives are detected but not loaded or compared automatically.
- Full feature-generation leakage review, PyTorch/ONNX/MT5 parity, and broker-specific execution replay require additional inputs and future implementation.
- Selected files are processed locally; no project data is uploaded to a TradeGuard service.

TradeGuard is alpha software. It is not a trading bot, broker connection or profitability guarantee.