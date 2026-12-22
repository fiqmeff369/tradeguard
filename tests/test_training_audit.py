import json
from pathlib import Path

import pandas as pd

from tradeguard.project_audit import run_quick_audit
from tradeguard.training import TrainingRun, audit_training_manifest


def _create_complete_run(root: Path, run_id: str = "complete-run") -> Path:
    (root / ".git").mkdir(exist_ok=True)
    (root / ".git" / "HEAD").write_text("a" * 40, encoding="utf-8")
    (root / "train.py").write_text("# training entrypoint\n", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'example-training-project'\n",
        encoding="utf-8",
    )
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "rows.csv").write_text(
        "sample_id,split,value\na,train,1\nb,train,2\nc,validation,3\n",
        encoding="utf-8",
    )
    (root / "artifacts").mkdir(exist_ok=True)
    (root / "artifacts" / "model.bin").write_bytes(b"trained model bytes")

    with TrainingRun(
        root,
        run_id=run_id,
        framework="custom",
        training_entrypoint="train.py",
        config={"epochs": 4},
        seed=123,
    ) as run:
        dataset_id = run.register_dataset("data/rows.csv")
        source_frame = pd.read_csv(root / "data" / "rows.csv")
        run.record_partitions_from_frame(
            dataset_id,
            source_frame,
            split_column="split",
            row_id_column="sample_id",
        )
        run.record_preprocessing_fit(
            "normalizer",
            dataset_id=dataset_id,
            fit_row_ids=["a", "b"],
        )
        run.record_fit_operation(
            "model.fit",
            dataset_id=dataset_id,
            row_ids=["a", "b"],
            expected_split="train",
            stage="model_training",
        )
        run.record_feature_schema(["feature"], dtypes={"feature": "float32"}, target_columns=["target"])
        run.record_model_artifact("artifacts/model.bin", framework="custom")
    return root / "artifacts" / "tradeguard_training_manifest.json"


def test_audit_training_manifest_verifies_dataset_model_and_run(tmp_path):
    manifest = _create_complete_run(tmp_path)
    report = audit_training_manifest(
        tmp_path,
        manifest_json=manifest.relative_to(tmp_path).as_posix(),
        expected_run_id="complete-run",
    )
    assert report["status"] == "PASS"
    assert report["checks"]["run_completion"] == "PASS"
    assert report["checks"]["dataset_data/rows.csv_sha256"] == "PASS"
    assert report["checks"]["model_artifact_0_sha256"] == "PASS"


def test_v08_auditor_keeps_legacy_v07_csv_identity_contract(tmp_path):
    manifest_path = _create_complete_run(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["datasets"][0]["row_identity_contract"]["source_verification"] = "csv"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "PASS"
    assert report["checks"]["dataset_data/rows.csv_source_split_identity"] == "PASS"


def test_audit_training_manifest_detects_dataset_byte_change(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "data" / "rows.csv").write_text(
        "sample_id,split,value\na,train,999\nb,train,2\nc,validation,3\n",
        encoding="utf-8",
    )
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["dataset_data/rows.csv_sha256"] == "FAIL"
    assert report["checks"]["dataset_data/rows.csv_source_split_identity"] == "PASS"


def test_audit_training_manifest_detects_split_sample_substitution(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "data" / "rows.csv").write_text(
        "sample_id,split,value\nx,train,1\nb,train,2\nc,validation,3\n",
        encoding="utf-8",
    )
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["dataset_data/rows.csv_source_split_identity"] == "FAIL"


def test_audit_training_manifest_detects_source_split_overlap(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "data" / "rows.csv").write_text(
        "sample_id,split,value\na,train,1\nb,train,2\na,validation,3\n",
        encoding="utf-8",
    )
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["dataset_data/rows.csv_source_split_identity"] == "FAIL"
    assert any("assigned to more than one split" in item for item in report["errors"])


def test_audit_training_manifest_detects_model_artifact_change(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "artifacts" / "model.bin").write_bytes(b"changed model")
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["model_artifact_0_sha256"] == "FAIL"


def test_audit_training_manifest_detects_fit_membership_failure(tmp_path):
    manifest_path = _create_complete_run(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["preprocessing"][0]["membership_status"] = "FAIL"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["fit_0_membership"] == "FAIL"


def test_audit_training_manifest_detects_entrypoint_source_change(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "train.py").write_text("# modified training entrypoint\n", encoding="utf-8")
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["training_entrypoint_source"] == "FAIL"


def test_audit_training_manifest_detects_dependency_file_change(tmp_path):
    _create_complete_run(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'changed-training-project'\n",
        encoding="utf-8",
    )
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["dependency_file_0"] == "FAIL"


def test_audit_training_manifest_detects_fit_input_sample_count_mismatch(tmp_path):
    manifest_path = _create_complete_run(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["fit_operations"][0].update({
        "expected_sample_count": 99,
        "fit_row_count": 2,
        "sample_count_status": "FAIL",
    })
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["fit_0_sample_count"] == "FAIL"


def test_audit_training_manifest_detects_expected_run_mismatch(tmp_path):
    _create_complete_run(tmp_path)
    report = audit_training_manifest(tmp_path, expected_run_id="another-run")
    assert report["status"] == "FAIL"
    assert report["checks"]["run_id"] == "FAIL"


def test_quick_audit_integrates_training_run_reproducibility_check(tmp_path):
    _create_complete_run(tmp_path, run_id="quick-audit-run")
    (tmp_path / "tradeguard_audit.json").write_text(
        json.dumps({
            "training_run_manifest_audit": {
                "manifest_json": "artifacts/tradeguard_training_manifest.json",
                "expected_run_id": "quick-audit-run",
            }
        }),
        encoding="utf-8",
    )
    report = run_quick_audit(tmp_path)
    item = next(
        result for result in report["results"]
        if result["check"] == "Training run reproducibility manifest"
    )
    assert item["status"] == "PASS"
