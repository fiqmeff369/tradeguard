# TradeGuard Studio — Windows desktop app

TradeGuard Studio is a native Windows desktop application. The intended user experience is a normal install-and-launch flow: one installer, a Start Menu shortcut, and a project-first audit screen.

## For users

When a verified installer is available:

1. Download the `TradeGuard-Studio-Windows-Installer` artifact from the latest successful **Windows desktop build** in GitHub Actions, or use the installer attached to a verified GitHub Release.
2. Run `TradeGuard-Setup-0.6.0.exe` and follow the setup screens.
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

- Quick Audit scans a selected project folder for OHLCV/spread profiling, explicit MTF availability timestamps, Python AST and Jupyter pipeline analysis, actual row-level split and label-window validation, ONNX graph and synthetic runtime checks, and optional explicit execution scenarios.
- CSV OHLCV and MTF audits run in bounded-memory chunks. Duplicate timestamp counts are exact using a temporary disk-backed index; large-file medians and quantiles use a bounded deterministic sample and are labelled as approximate.
- Reports include a run ID, UTC timestamps, runtime versions, audit settings and source file metadata. General inventory does not hash every file; the optional training manifest hashes its CSV and ties that hash to the row-level audit snapshot.
- Python and notebook source is parsed but never executed. The AST analyzer reports preprocessing/split flow signals and selected feature transforms; no findings do not prove that dynamic runtime behavior is safe.
- Row-level temporal audit reads the CSV and split assignment configured in tradeguard_audit.json. It checks row identities, split chronology, label horizons, purge/embargo gaps and timestamp overlap; it cannot prove the training program consumed those exact rows.
- PyTorch checkpoints and NPZ tensor archives are detected but not loaded or compared automatically.
- AST leakage analysis is static and conservative. It does not execute notebooks, resolve every dynamic call or prove the runtime tensor contents. A clean scan is not a safety certificate. Synthetic ONNX runtime tests do not establish PyTorch/ONNX/MT5 parity. Execution scenarios are simplified estimates, not broker-specific tick replay.
- Selected files are processed locally; no project data is uploaded to a TradeGuard service.

TradeGuard is alpha software. It is not a trading bot, broker connection or profitability guarantee.