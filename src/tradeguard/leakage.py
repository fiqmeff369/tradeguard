"""Heuristic source-code leakage scanner; absence of matches is not proof of safety."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PATTERNS = (
    ("negative_shift", re.compile(r"\.shift\s*\(\s*-\s*\d*")),
    ("backfill", re.compile(r"\.(?:bfill|backfill)\s*\(")),
    ("centered_rolling", re.compile(r"\.rolling\s*\([^\n]*center\s*=\s*True", re.I)),
    ("fit_transform", re.compile(r"\b(?:fit_transform)\s*\(")),
    ("random_split", re.compile(r"\btrain_test_split\s*\(")),
    ("future_index", re.compile(r"\biloc\s*\[[^\]]*\+\s*1")),
)


def scan_python_file(path: str | Path) -> dict[str, Any]:
    """Find suspicious code patterns and return exact file/line evidence."""
    source_path = Path(path)
    try:
        lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"path": str(source_path), "readable": False, "findings": [], "error": str(exc)}

    findings: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for code, pattern in PATTERNS:
            if pattern.search(line):
                findings.append({
                    "rule": code,
                    "line": number,
                    "evidence": stripped[:240],
                    "severity": "REVIEW",
                })
    return {"path": str(source_path), "readable": True, "lines_scanned": len(lines), "findings": findings}


def scan_python_project(folder: str | Path, *, max_files: int = 500) -> dict[str, Any]:
    """Scan bounded Python source files; never infer that no matches means no leakage."""
    root = Path(folder).expanduser().resolve()
    ignored = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist", ".tox"}
    files = sorted(
        path for path in root.rglob("*.py")
        if not any(part in ignored for part in path.parts)
    )
    truncated = len(files) > max_files
    files = files[:max_files]
    reports = [scan_python_file(path) for path in files]
    findings = [
        {"file": str(Path(report["path"]).relative_to(root)), **finding}
        for report in reports for finding in report.get("findings", [])
    ]
    unreadable = sum(not report.get("readable", False) for report in reports)
    return {
        "files_scanned": len(files),
        "files_available": len(files) if not truncated else f">{max_files}",
        "scan_truncated": truncated,
        "unreadable_files": unreadable,
        "finding_count": len(findings),
        "findings": findings,
        "interpretation": (
            "Heuristic matches require human review; patterns may be intentional label construction."
            if findings else
            "No configured heuristic matched. This does not prove the pipeline is free of look-ahead leakage."
        ),
    }
