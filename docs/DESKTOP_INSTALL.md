# TradeGuard Studio — Windows desktop app

TradeGuard Studio is moving to a native Windows desktop experience. The intended end-user flow is the same general pattern as desktop tools such as Netron: download one installer, install the application, and launch it from the Start Menu.

## For users

1. Open the repository's **Releases** page.
2. Download `TradeGuard-Setup-0.3.0.exe`.
3. Run the installer and follow the setup screens.
4. Launch **TradeGuard Studio** from the Windows Start Menu.
5. Choose Data Integrity, ONNX Inspector, Execution Simulator or Audit Reports from the application sidebar.

The installer bundles the Python runtime and application dependencies. End users do not need to install Python, open Command Prompt, run pip, or start a browser server.

The first release is not code-signed yet, so Windows may show an unknown-publisher warning. Users should download only from this repository's official Releases page. Code signing is a separate release-hardening step.

## For maintainers

The Windows installer is built by `.github/workflows/desktop-build.yml` on pushes to `main`, on version tags, and on manual dispatch.

The workflow:
- installs desktop and ONNX dependencies on a Windows runner;
- compiles the source and runs the tests;
- packages the native GUI with PyInstaller;
- creates a per-user installer with Inno Setup;
- uploads the installer as a workflow artifact;
- attaches the installer to a GitHub Release when the workflow is triggered by a `v*` tag.

To reproduce the build locally on Windows with Python 3.10+ and Inno Setup installed, run:

```powershell
.\scripts\build_windows.ps1
```

The generated standalone app is in `dist\TradeGuardStudio\`. The installer is in `dist\installer\`.

## Notes

- The app processes selected files locally. It does not upload datasets or ONNX files to a TradeGuard service.
- ONNX support is bundled in the installer.
- The current execution calculator is a simplified round-trip estimate, not a full tick-level broker emulator.
- The desktop version is alpha software; passing checks are limited to the checks actually implemented.
