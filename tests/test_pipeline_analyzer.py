from pathlib import Path
import json

from tradeguard.pipeline_analyzer import analyze_pipeline_project


def _rules(report):
    return {finding["rule"] for finding in report["findings"]}


def test_ast_detects_scaler_fit_before_split_and_random_split(tmp_path: Path):
    source = tmp_path / "train.py"
    source.write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "scaler = StandardScaler()\n"
        "X_scaled = scaler.fit_transform(X)\n"
        "X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert report["status"] == "WARNING"
    assert "scaler_fit_before_split" in _rules(report)
    assert "non_temporal_splitter" in _rules(report)
    assert report["documents"][0]["summary"]["split_calls"] == 1


def test_training_only_scaler_fit_is_not_flagged_as_full_dataset_fit(tmp_path: Path):
    (tmp_path / "train.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)\n"
        "scaler = StandardScaler()\n"
        "X_train_scaled = scaler.fit_transform(X_train)\n"
        "X_test_scaled = scaler.transform(X_test)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "scaler_fit_before_split" not in _rules(report)
    assert "scaler_fit_non_training_input" not in _rules(report)
    assert "scaler_fit_scope_unverified" not in _rules(report)
    assert "non_temporal_splitter" not in _rules(report)


def test_ast_traces_feature_engineering_and_target_column_selection(tmp_path: Path):
    (tmp_path / "features.py").write_text(
        "FEATURE_COLUMNS = ['open', 'close', 'future_return']\n"
        "features = frame[FEATURE_COLUMNS].rolling(5).mean()\n"
        "labels = frame['future_return']\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(
        tmp_path,
        target_column="future_return",
        feature_columns=["open", "close", "future_return"],
    )

    rules = _rules(report)
    assert "target_in_configured_feature_columns" in rules
    assert "target_column_in_feature_selection" in rules
    assert any(event["kind"] == "feature_transform" for event in report["documents"][0]["feature_transform_events"])
    assert any(
        edge["source"] == "frame" and edge["output"] == "features"
        for edge in report["documents"][0]["data_flow"]["direct_edges"]
    )


def test_notebook_cells_are_analyzed_in_order_and_never_executed(tmp_path: Path):
    notebook = {
        "cells": [
            {"cell_type": "code", "source": [
                "from sklearn.preprocessing import StandardScaler\n",
                "scaler = StandardScaler()\n",
                "X_scaled = scaler.fit_transform(X)\n",
            ]},
            {"cell_type": "markdown", "source": ["This is documentation."]},
            {"cell_type": "code", "source": [
                "from sklearn.model_selection import train_test_split\n",
                "X_train, X_test = train_test_split(X_scaled, shuffle=False)\n",
                "open('should_not_exist.txt', 'w').write('executed')\n",
            ]},
        ]
    }
    (tmp_path / "training.ipynb").write_text(json.dumps(notebook), encoding="utf-8")

    report = analyze_pipeline_project(tmp_path)

    assert report["notebooks_scanned"] == 1
    finding = next(x for x in report["findings"] if x["rule"] == "scaler_fit_before_split")
    assert finding["cell"] == 0
    assert (tmp_path / "should_not_exist.txt").exists() is False


def test_notebook_magic_lines_are_ignored_without_losing_later_cells(tmp_path: Path):
    notebook = {
        "cells": [
            {"cell_type": "code", "source": [
                "%matplotlib inline\n",
                "values = frame['close'].shift(-1)\n",
            ]},
        ]
    }
    (tmp_path / "magic.ipynb").write_text(json.dumps(notebook), encoding="utf-8")

    report = analyze_pipeline_project(tmp_path)

    assert "negative_shift" in _rules(report)
    assert report["parse_errors"] == []


def test_ast_parse_errors_are_reported_and_clean_scan_is_not_pass(tmp_path: Path):
    (tmp_path / "broken.py").write_text("def train(:\n    pass\n", encoding="utf-8")
    (tmp_path / "clean.py").write_text("features = frame[['open', 'close']]\n", encoding="utf-8")

    report = analyze_pipeline_project(tmp_path)

    assert report["status"] == "WARNING"
    assert len(report["parse_errors"]) == 1
    assert report["finding_count"] == 0


def test_large_source_is_not_loaded_or_marked_as_pass(tmp_path: Path):
    (tmp_path / "huge.py").write_text("x = 1\n" * 30, encoding="utf-8")

    report = analyze_pipeline_project(tmp_path, max_file_bytes=10)

    assert report["status"] == "WARNING"
    assert report["documents"][0]["status"] == "NOT RUN"
    assert report["documents"][0]["reason"] == "source_size_limit"


def test_training_variables_are_traced_through_custom_names_and_transforms(tmp_path: Path):
    (tmp_path / "train.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "X_a, X_b, y_a, y_b = train_test_split(X, y, shuffle=False)\n"
        "X_features = X_a[['open', 'close']].rolling(3).mean()\n"
        "scaler = StandardScaler()\n"
        "scaled_train = scaler.fit_transform(X_features)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "scaler_fit_non_training_input" not in _rules(report)
    assert "scaler_fit_scope_unverified" not in _rules(report)
    assert "X_a" in report["documents"][0]["summary"]["training_variables_traced"]
    assert "X_features" in report["documents"][0]["summary"]["training_variables_traced"]
    assert any(
        edge["source"] == "X_a" and edge["output"] == "X_features"
        for edge in report["documents"][0]["data_flow"]["direct_edges"]
    )


def test_kfold_is_not_assumed_temporal_even_without_shuffle(tmp_path: Path):
    (tmp_path / "cv.py").write_text(
        "from sklearn.model_selection import KFold\n"
        "cv = KFold(n_splits=5, shuffle=False)\n"
        "for train_idx, test_idx in cv.split(X):\n"
        "    pass\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "non_temporal_splitter" in _rules(report)


def test_training_provenance_does_not_leak_across_function_scopes(tmp_path: Path):
    (tmp_path / "scopes.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def make_split(X, y):\n"
        "    X_a, X_b, y_a, y_b = train_test_split(X, y, shuffle=False)\n"
        "    return X_a, X_b, y_a, y_b\n"
        "def independent_fit(scaler, X_a):\n"
        "    return scaler.fit_transform(X_a)\n",
        encoding="utf-8",
    )

    report = analyze_pipeline_project(tmp_path)

    assert "scaler_fit_scope_unverified" in _rules(report)


def test_invalid_notebook_cell_does_not_hide_later_cells(tmp_path: Path):
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["def broken(:\n", "    pass\n"]},
            {"cell_type": "code", "source": ["features = frame['close'].shift(-1)\n"]},
        ]
    }
    (tmp_path / "partially_broken.ipynb").write_text(json.dumps(notebook), encoding="utf-8")

    report = analyze_pipeline_project(tmp_path)

    assert report["status"] == "WARNING"
    assert "negative_shift" in _rules(report)
    assert report["parse_errors"][0]["cell"] == 0
    assert report["parse_errors"][0]["source_line"] == 1
