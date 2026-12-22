from pathlib import Path

from tradeguard.interprocedural import analyze_interprocedural_project
from tradeguard.pipeline_analyzer import analyze_pipeline_project


def _rules(report):
    return {item["rule"] for item in report["findings"]}


def test_training_provenance_flows_through_helpers_and_transformer_fit(tmp_path: Path):
    (tmp_path / "train.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def split_rows(X, y):\n"
        "    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)\n"
        "    return X_train, X_test, y_train, y_test\n"
        "def make_features(X):\n"
        "    return X.rolling(3).mean()\n"
        "def fit_scaler(X):\n"
        "    scaler = StandardScaler()\n"
        "    return scaler.fit_transform(X)\n"
        "X_train, X_test, y_train, y_test = split_rows(X, y)\n"
        "X_train_features = make_features(X_train)\n"
        "scaled_train = fit_scaler(X_train_features)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "interprocedural_scaler_fit_unverified" not in _rules(report)
    assert "scaler_fit_scope_unverified" not in _rules(report)
    assert report["interprocedural"]["functions_analyzed"] == 3
    assert {
        (item["file"], item["line"])
        for item in report["interprocedural"]["safe_fit_sites"]
    } == {("train.py", 10)}


def test_non_training_split_output_reaching_helper_fit_is_flagged(tmp_path: Path):
    (tmp_path / "train.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def fit_scaler(X):\n"
        "    scaler = StandardScaler()\n"
        "    return scaler.fit_transform(X)\n"
        "X_train, X_test = train_test_split(X, shuffle=False)\n"
        "scaled = fit_scaler(X_test)\n",
        encoding="utf-8",
    )

    report = analyze_interprocedural_project(tmp_path)

    assert "interprocedural_scaler_fit_unverified" in _rules(report)
    finding = report["findings"][0]
    assert finding["file"] == "train.py"
    assert finding["callee"] == "train.fit_scaler"
    assert "NON_TRAIN_SPLIT" in finding["argument_origins"]


def test_cross_module_imports_and_return_values_preserve_training_provenance(tmp_path: Path):
    package = tmp_path / "pipeline"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "splitter.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "def split_rows(X, y):\n"
        "    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)\n"
        "    return X_train, X_test, y_train, y_test\n",
        encoding="utf-8",
    )
    (package / "features.py").write_text(
        "def make_features(X):\n"
        "    return X.rolling(5).mean()\n",
        encoding="utf-8",
    )
    (package / "scaling.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "def fit_scaler(X):\n"
        "    scaler = StandardScaler()\n"
        "    return scaler.fit_transform(X)\n",
        encoding="utf-8",
    )
    (package / "train.py").write_text(
        "from .splitter import split_rows\n"
        "from .features import make_features\n"
        "from .scaling import fit_scaler\n"
        "X_train, X_test, y_train, y_test = split_rows(X, y)\n"
        "X_train_features = make_features(X_train)\n"
        "scaled = fit_scaler(X_train_features)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "interprocedural_scaler_fit_unverified" not in _rules(report)
    assert "scaler_fit_scope_unverified" not in _rules(report)
    assert report["interprocedural"]["call_edge_count"] >= 3


def test_untraced_nontraining_data_passed_to_fit_helper_is_flagged(tmp_path: Path):
    (tmp_path / "train.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "def fit_scaler(X):\n"
        "    scaler = StandardScaler()\n"
        "    return scaler.fit_transform(X)\n"
        "scaled = fit_scaler(full_dataset)\n",
        encoding="utf-8",
    )

    report = analyze_interprocedural_project(tmp_path)

    assert len(report["findings"]) == 1
    assert report["findings"][0]["rule"] == "interprocedural_scaler_fit_unverified"
    assert report["findings"][0]["input_arguments"] == ["full_dataset"]


def test_source_is_parsed_but_never_executed(tmp_path: Path):
    marker = tmp_path / "should_not_exist.txt"
    (tmp_path / "train.py").write_text(
        f"open({str(marker)!r}, 'w').write('executed')\n"
        "def prepare(X):\n"
        "    return X\n",
        encoding="utf-8",
    )

    report = analyze_interprocedural_project(tmp_path)

    assert report["files_scanned"] == 1
    assert marker.exists() is False


def test_interprocedural_parse_error_is_reported(tmp_path: Path):
    (tmp_path / "broken.py").write_text("def train(:\n", encoding="utf-8")

    report = analyze_interprocedural_project(tmp_path)

    assert report["status"] == "WARNING"
    assert report["parse_errors"]


def test_project_source_byte_budget_is_reported_as_truncated(tmp_path: Path):
    (tmp_path / "a.py").write_text("value_a = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("value_b = 2\n", encoding="utf-8")

    report = analyze_interprocedural_project(
        tmp_path,
        max_total_source_bytes=13,
    )

    assert report["scan_truncated"] is True
    assert report["source_bytes_analyzed"] <= 13
    assert any(
        item["reason"] == "project_source_size_limit"
        for item in report["parse_errors"]
    )
