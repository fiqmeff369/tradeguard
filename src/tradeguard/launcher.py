"""Launch TradeGuard Studio from the installed command."""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    try:
        from streamlit.web import cli as stcli
    except ImportError as exc:
        raise SystemExit(
            "Install the GUI dependencies with: "
            "pip install 'tradeguard-toolkit[studio]'"
        ) from exc

    script = Path(__file__).with_name("studio.py")
    sys.argv = ["streamlit", "run", str(script), *sys.argv[1:]]
    raise SystemExit(stcli.main())
