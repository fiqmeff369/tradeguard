from pathlib import Path

from tradeguard.leakage import scan_python_file, scan_python_project


def test_scanner_reports_suspicious_patterns_with_line_numbers(tmp_path: Path):
    source = tmp_path / "pipeline.py"
    source.write_text(
        "features = frame['close'].shift(-1)\n"
        "features = features.bfill()\n"
        "train_test_split(X, y)\n",
        encoding="utf-8",
    )
    report = scan_python_file(source)
    assert [item["rule"] for item in report["findings"]] == [
        "negative_shift", "backfill", "random_split"
    ]
    assert [item["line"] for item in report["findings"]] == [1, 2, 3]


def test_clean_scan_is_not_a_pass(tmp_path: Path):
    (tmp_path / "pipeline.py").write_text("features = frame[['open', 'close']]\n", encoding="utf-8")
    report = scan_python_project(tmp_path)
    assert report["finding_count"] == 0
    assert "does not prove" in report["interpretation"]
