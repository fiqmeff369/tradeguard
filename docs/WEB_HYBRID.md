# Alpha Fusion Tools Web (Hybrid)

Alpha Fusion Tools Web is a static browser workspace hosted on GitHub Pages and paired with
an optional Python connector running on the user's own computer. GitHub Pages serves
only HTML, CSS and JavaScript; the Python audit engine runs locally.

## What the web workspace exposes

- **OHLCV integrity:** CSV timestamps, ordering, duplicates and OHLC consistency.
- **MTF availability:** verifies that supplied source-availability timestamps do not
  occur after each decision timestamp.
- **Universal dataset inspector:** uses Alpha Fusion Tools's registered adapters for CSV,
  JSONL/NDJSON, SQLite, Parquet, Feather and Arrow IPC, and HDF5.
- **ONNX inspection:** inspects model graph metadata through the local ONNX tools.
- **Project and provenance audit:** accepts a ZIP of the project root, runs the
  existing project auditor, and verifies
  `artifacts/alpha-fusion-tools_training_manifest.json` when present.

Dataset adapter registration remains framework-neutral. SQLite is opened read-only.
Parquet, Feather and Arrow require the `arrow` extra; HDF5 requires the `hdf5`
extra; ONNX inspection requires the `web` extra.

## Framework provenance

The generic TrainingRun manifest is not tied to one ML framework. Existing
instrumentation adapters can record actual calls for PyTorch, TensorFlow/Keras,
scikit-learn, XGBoost, LightGBM, CatBoost, Lightning and Hugging Face Trainer.
The web project audit verifies the recorded manifest and reports framework names
found in its fit-operation evidence.

This is an evidence-based workflow: framework calls are recorded only when the
training code explicitly uses Alpha Fusion Tools's wrappers. Static source inspection alone
cannot prove that a training call was instrumented. Alpha Fusion Tools does not run uploaded
Python, notebooks, shell scripts or training jobs.


## Instrument a training pipeline

A manifest is evidence emitted by the training process, not guessed later from a
model file. For example, a scikit-learn pipeline can record the actual fit boundary:

```python
from alpha-fusion-tools.training import TrainingRun
from alpha-fusion-tools.integrations import fit_sklearn

with TrainingRun(
    project_root,
    framework="scikit-learn",
    config={"random_state": 42},
) as run:
    dataset_id = run.register_dataset("data/train.csv")
    run.record_split(dataset_id, "train", train_sample_ids)

    fit_sklearn(
        run,
        estimator,
        X_train,
        y_train,
        dataset_id=dataset_id,
        train_row_ids=train_sample_ids,
    )

    # Save the fitted model before recording its artifact.
    joblib.dump(estimator, project_root / "artifacts/model.joblib")
    run.record_model_artifact("artifacts/model.joblib", framework="scikit-learn")
```

For other ecosystems, use the corresponding explicit wrappers:
`run_pytorch_training`, `fit_keras`, `fit_lightning`, `train_xgboost`,
`train_lightgbm`, `fit_catboost` or `train_huggingface`. Register the source
dataset and exact training sample IDs when those identities are available. If a
framework object cannot expose exact row IDs, the manifest records that limitation
instead of claiming row-level verification.

After the training run finishes, include the project root in a ZIP archive and
upload it in **Project & provenance**. Alpha Fusion Tools checks the manifest hashes and
recorded fit evidence; it does not repeat or execute the training run.

## Install and run the local connector

From the repository root:

```bash
python -m pip install -e ".[web,arrow,hdf5]"
alpha-fusion-tools-web-connector
```

Keep the terminal open while using the website. The connector binds only to
`127.0.0.1:8765`. Do not expose it on a public network interface.

For local frontend development:

```bash
python -m http.server 5500 --directory web
```

Open `http://127.0.0.1:5500`. This development origin is allowed by default.
The production browser origin is `https://fiqmeff369.github.io`. For a different
trusted website origin, set `TRADEGUARD_WEB_ORIGINS` to an explicit comma-separated
allowlist before starting the connector.

## API endpoints

- `GET /health` — connector version, capabilities and supported extensions.
- `POST /v1/audit/ohlcv` — CSV OHLCV audit.
- `POST /v1/audit/mtf` — CSV point-in-time availability audit.
- `POST /v1/inspect/dataset?filename=...` — raw dataset bytes; extension selects
  the adapter. Optional `table`, `group` and `batch_size` parameters configure
  SQLite/HDF5 and batched readers.
- `POST /v1/inspect/onnx` — ONNX bytes.
- `POST /v1/audit/project` — ZIP archive of a project root; runs project checks and
  the training-manifest audit if a manifest exists.

## Security and privacy

- GitHub Pages hosts only the static website; no Alpha Fusion Tools cloud backend receives
  uploaded project data.
- Files are sent to the user's loopback connector only after the user starts an
  audit.
- The connector rejects non-loopback Host headers and unapproved browser origins.
- Upload sizes, ZIP entry count, total expanded size, compression ratios, path
  traversal and symbolic links are checked.
- SQLite is read-only. Uploaded project code is never executed.
- Reports may contain project-relative filenames, audit findings and manifest
  metadata. Review reports before sharing them.

## GitHub Pages deployment

The workflow in `.github/workflows/pages.yml` deploys the static `web/` directory
when changes reach `main`. In repository settings, open **Settings → Pages**,
then set **Build and deployment → Source** to **GitHub Actions**. The first
deployment requires this one-time repository setting. After saving it, open
**Actions → Deploy Alpha Fusion Tools Web → Run workflow**, choose branch `main`, and
start the workflow.

## Limitations

- Project uploads are ZIP archives; direct folder upload is not supported yet.
- A training manifest can verify only evidence that was actually recorded. Missing
  or uninstrumented evidence is not treated as PASS.
- Optional format adapters require their corresponding dependencies.
- A clean report is not proof of zero leakage, model correctness or profitability.
