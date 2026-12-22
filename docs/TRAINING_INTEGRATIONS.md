# Generic training provenance and framework integrations

TradeGuard v0.9.0 adds a framework-neutral runtime provenance API. It is intended
for machine-learning and trading-AI projects regardless of model architecture,
market, asset class, or framework.

## What is recorded

A TrainingRun manifest can connect:

- a unique run ID, UTC start/end times, success/failure status and training entrypoint;
- local Git revision, Python/platform information and installed framework versions;
- user-supplied training configuration, seeds and run metadata;
- dataset paths, file SHA-256, byte size, detected format, row count and ordered columns;
- exact train/validation/test sample-ID digests and cross-split overlaps;
- preprocessing fit calls and whether their supplied sample IDs are contained in
  the registered training split;
- transformation names, input/output dataset references, library and parameters;
- feature names, order, dtypes and target columns;
- exported model artifact paths, formats, SHA-256 hashes and byte sizes.

The manifest uses the schema identifier tradeguard.training-run-manifest
(version 1). It is separate from the existing tradeguard.dataset-manifest
used by Quick Audit for CSV row-level temporal checks.

## Framework-neutral quick start

Call load_dataset at the point where the pipeline passes its source file to
the data loader. Record the exact row IDs created by the actual split operation.
Then wrap fit calls and register the exported model:

~~~python
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from tradeguard.training import TrainingRun
from tradeguard.integrations import fit_sklearn

PROJECT = Path(__file__).resolve().parent

with TrainingRun(
    PROJECT,
    framework="scikit-learn",
    training_entrypoint="train.py",
    config={"model": "LogisticRegression", "C": 1.0},
    seed={"python": 42, "numpy": 42},
) as run:
    dataset_id, frame = run.load_dataset(
        "data/final_training_rows.csv",
        pd.read_csv,
        role="final-training-table",
    )

    # Capture partition IDs from the same loaded table. Since the source is CSV,
    # Quick Audit can later recompute these split digests from the original bytes.
    run.record_partitions_from_frame(
        dataset_id,
        frame,
        split_column="split",
        row_id_column="sample_id",
        split_values={"train": "train", "validation": "validation"},
    )
    train_ids = frame.loc[frame["split"] == "train", "sample_id"].tolist()

    X_train = frame.loc[frame["split"] == "train", ["feature_a", "feature_b"]]
    y_train = frame.loc[frame["split"] == "train", "target"]

    scaler = StandardScaler()
    run.fit_preprocessor(
        scaler,
        X_train,
        dataset_id=dataset_id,
        fit_row_ids=train_ids,
        library="scikit-learn",
    )
    X_scaled = run.apply_transform(
        "StandardScaler.transform",
        X_train,
        scaler.transform,
        input_dataset_ids=[dataset_id],
        library="scikit-learn",
        parameters={"with_mean": True, "with_std": True},
    )

    model = LogisticRegression(C=1.0, random_state=42)
    fit_sklearn(
        run,
        model,
        X_scaled,
        y_train,
        dataset_id=dataset_id,
        train_row_ids=train_ids,
        parameters={"C": 1.0},
    )

    # Save the trained model using the project's preferred serialization.
    # Register its exact output file after the save has completed.
    # run.record_model_artifact("artifacts/model.joblib", framework="scikit-learn")
~~~

Use the row IDs from the real arrays, frames, tensors or dataset subsets passed
to each operation. Do not create placeholder IDs solely to make a check pass.


## Dataset formats and streaming source audits

The built-in adapters use the Python standard library for CSV, JSON Lines and
read-only SQLite tables/views. Parquet, Feather and Arrow IPC use PyArrow;
HDF5 uses h5py. Both scientific-format dependencies are optional.

Install Arrow support with:

~~~bash
pip install tradeguard-toolkit[arrow]
~~~

Install HDF5 support with:

~~~bash
pip install tradeguard-toolkit[hdf5]
~~~

Supported suffixes are .csv, .jsonl, .ndjson, .sqlite, .sqlite3, .db,
.parquet, .pq, .feather, .arrow, .ipc, .h5 and .hdf5. SQLite reads a
single table/view automatically; when a database contains multiple tables,
supply format_options={"table": "training_rows"}. HDF5 expects a group whose
direct child datasets share one row dimension; select the group using
format_options={"group": "/training"}. Both adapters stream only selected
columns in bounded batches. Metadata inspection records row count and columns.

For desktop Quick Audit, select a table or group per source file in
tradeguard_audit.json:

~~~json
{
  "dataset_format_options": {
    "datasets/prices.sqlite": {
      "table": "training_rows",
      "batch_size": 8192
    },
    "datasets/features.h5": {
      "group": "/training",
      "batch_size": 4096
    }
  }
}
~~~

The keys may be project-relative paths or unique file names. Explicit source
selection is required when a SQLite database has multiple tables/views or an
HDF5 file has its tabular datasets inside a non-root group. TradeGuard never
guesses which table/group is the training dataset.

Source split
audits stream selected identity columns in batches and use a temporary SQLite
index for exact duplicate-aware row-ID digests; they do not need to materialize
the entire dataset in memory for CSV, JSONL/NDJSON, SQLite, Parquet, Feather,
Arrow IPC, or supported columnar HDF5 groups.
Feather V2/IPC is read in record batches; Feather V1 may require PyArrow's
table reader fallback, which can materialize that file in memory.

A file registered by the actual training pipeline can capture split IDs
directly:

~~~python
dataset_id = run.register_dataset(
    "data/final_rows.parquet",
    format_options={"batch_size": 16384},
)
run.record_partitions_from_source(
    dataset_id,
    split_column="split",
    row_id_column="sample_id",
    split_values={"train": "train", "validation": "val", "test": "test"},
)
~~~

When the loader already created the split tables, use the frame recorder on the
exact loaded table instead. Quick Audit then recomputes the split digests from
the registered source file and compares them to the recorded identities.

Custom adapters implement format_name, extensions, inspect(path, options=...)
and iter_records(path, columns=..., options=...), then register themselves with
register_dataset_format_adapter(). Registered suffixes are added to project
discovery dynamically, so Quick Audit can identify and inspect those custom
files without editing its built-in suffix list. This lets teams add database,
HDF5, Zarr, TFRecord or other source formats without changing TrainingRun.
A custom adapter only receives source-level verification when it is installed
and registered in the environment performing the audit.

## Framework adapters

The adapters are deliberately thin. They do not require all frameworks to be
installed, and they do not monkey-patch a process.

### PyTorch

PyTorch has no universal fit method because training loops are user-defined.
Wrap the actual loop callable:

~~~python
from tradeguard.integrations import run_pytorch_training

run_pytorch_training(
    run,
    lambda: train_loop(model, train_loader, optimizer, epochs=20),
    model=model,
    train_dataset=train_loader,
    dataset_id=dataset_id,
    train_row_ids=train_sample_ids,
    parameters={"epochs": 20, "optimizer": "AdamW"},
)
~~~

For Subset, custom samplers or distributed training, pass the exact IDs
represented by the samples used for fitting. A dataset object's length alone
does not prove which examples were visited.

### TensorFlow / Keras

~~~python
from tradeguard.integrations import fit_keras

history = fit_keras(
    run,
    model,
    x_train,
    y_train,
    dataset_id=dataset_id,
    train_row_ids=train_sample_ids,
    fit_kwargs={"epochs": 20, "batch_size": 256, "shuffle": False},
    parameters={"optimizer": "adam"},
)
~~~

### scikit-learn

~~~python
from tradeguard.integrations import fit_sklearn

fit_sklearn(
    run,
    estimator,
    X_train,
    y_train,
    dataset_id=dataset_id,
    train_row_ids=train_sample_ids,
    parameters={"estimator": type(estimator).__name__},
)
~~~

### XGBoost

~~~python
from tradeguard.integrations import train_xgboost

booster = train_xgboost(
    run,
    {"max_depth": 6, "eta": 0.05, "objective": "binary:logistic"},
    dtrain,
    dataset_id=dataset_id,
    train_row_ids=train_sample_ids,
    num_boost_round=500,
)
~~~

Install only the framework extra needed by the project, for example
pip install tradeguard-toolkit[pytorch],
pip install tradeguard-toolkit[tensorflow],
pip install tradeguard-toolkit[sklearn], or
pip install tradeguard-toolkit[xgboost]. The wrappers are lazy and the core
provenance recorder does not require those framework packages.


### Expanded framework adapters

Optional integrations are packaged separately and imported only when called:

- lightning extra enables fit_lightning() for PyTorch Lightning Trainer.fit.
- lightgbm extra enables train_lightgbm().
- catboost extra enables fit_catboost().
- transformers extra enables train_huggingface() for Transformers Trainer.train.
- run_training_callable() is the generic wrapper for JAX/Flax, custom CUDA
  kernels and other user-defined training loops.
- record_tensorflow_dataset() captures tf.data.Dataset cardinality and
  element specification.
- record_huggingface_dataset() captures Hugging Face Datasets column schema,
  row count, fingerprint and optional exact sample IDs.

As with the earlier adapters, these wrappers record only calls routed through
TradeGuard. They do not patch framework internals or guess the sample IDs
visited by custom samplers, distributed workers or filtered datasets.

When the input object exposes an unambiguous sample dimension (for example,
a pandas/NumPy array, XGBoost DMatrix, CatBoost Pool, Hugging Face Dataset,
or a standard full-coverage PyTorch DataLoader), the fit adapter compares
the number of supplied sample IDs with that input count. A mismatch records
FAIL. For custom samplers, batched TensorFlow datasets, or other inputs whose
sample cardinality cannot safely be inferred, the count check remains
NOT_VERIFIABLE rather than guessing. Preprocessor fit calls use the same
conservative count check and can block a fit when the supplied IDs do not
match the observable input count.

## Custom pipelines

For a custom training stack, call the same lifecycle methods directly:

~~~python
from tradeguard.training import TrainingRun

with TrainingRun(PROJECT, framework="custom", training_entrypoint="train.py") as run:
    dataset_id, data = run.load_dataset("data/train.parquet", custom_loader)
    run.record_split(dataset_id, "train", train_sample_ids)
    run.record_preprocessing_fit(
        "custom_normalizer",
        dataset_id=dataset_id,
        fit_row_ids=train_sample_ids,
        library="my-ml-package",
        parameters={"method": "robust"},
    )
    features = run.apply_transform(
        "feature_builder",
        data,
        build_features,
        input_dataset_ids=[dataset_id],
        library="my-feature-library",
        parameters={"lookback": 128},
    )
    run.record_feature_schema(
        ["open", "high", "low", "close"],
        dtypes={"open": "float32", "high": "float32"},
        target_columns=["target"],
    )
    run.record_event("custom_training_step", optimizer="custom", epochs=40)
    # Train and save model here.
    run.record_model_artifact("artifacts/model.bin", framework="custom")
~~~

record_framework_dataset() can also capture the type, length and shape
metadata of framework objects such as a PyTorch Dataset/DataLoader or a
TensorFlow dataset. Opaque sample identities still need to be supplied by the
pipeline.

## Provenance and audit boundaries

This is runtime instrumentation, not process-wide surveillance. TradeGuard does
not guess which files an arbitrary program opened, patch hidden framework
internals, or infer sample identities from tensor values. The strongest workflow
routes the real loader and fit calls through TradeGuard and provides the exact
stable sample IDs from the pipeline's actual split outputs.

The loader wrapper hashes the source before calling the supplied data-loader function,
then re-hashes it when the loader returns. This binds the recorded source bytes to
that call boundary, although TradeGuard cannot prove that an arbitrary loader
implementation did not ignore its path argument. It also captures loaded-object
type, length and shape metadata.

For supported file formats, record_partitions_from_frame() extracts sample IDs
from the actual loaded frame and records the split-column contract. The
reproducibility audit then re-reads the registered source with its matching
adapter and recomputes each split's row-ID multiset digest and count. The
record_partitions_from_source() hook can instead stream the source once and
capture all split identities using a temporary SQLite index. A mismatch between
the source file and the recorded split IDs, unknown labels or missing IDs fails
the audit. Formats without a registered adapter can still use explicit runtime
split hooks, but the source identity check remains WARNING until an adapter is
installed and registered.

A split digest proves the order-independent multiset of IDs supplied to the
split hook. A fit membership result is PASS only when exact fit IDs were
supplied and are contained in the registered split. Missing IDs remain
NOT_VERIFIABLE, never silently PASS.

To audit a saved training-run manifest independently:

~~~python
from tradeguard.training import audit_training_manifest

report = audit_training_manifest(
    PROJECT,
    manifest_json="artifacts/tradeguard_training_manifest.json",
    expected_run_id="the-run-id-you-expect",
)
print(report["status"], report["checks"])
~~~

Quick Audit can run the same verification when the project-root
tradeguard_audit.json contains:

~~~json
{
  "training_run_manifest_audit": {
    "manifest_json": "artifacts/tradeguard_training_manifest.json",
    "expected_run_id": "the-run-id-you-expect",
    "require_completed": true
  }
}
~~~

The audit re-hashes every registered dataset and model artifact, verifies the
run status and ID, checks split digest metadata and overlap reports, and
reviews preprocessing/model fit membership. Changed or missing files and
failed fit membership are FAIL findings. Missing sample-ID evidence is a
WARNING, not PASS.

The manifest captures the local Git revision when available, and hashes the
declared training entrypoint plus common project/dependency files when present.
The audit re-hashes those files to detect later changes. It does not archive
the complete source tree or guarantee that the code revision was the only code
executed. Runtime package versions are recorded for the supported framework adapters
that are installed; a full environment lock or container image is not embedded.
User-supplied seeds and configuration are recorded; the library does not reset
global random generators. Model artifact hashes bind
the manifest to the saved bytes but do not prove that the model is accurate or
safe. The manifest is not signed, so a party able to replace both an artifact
and the manifest can rewrite that evidence. Reproducibility also depends on
hardware, libraries, nondeterministic kernels, data access and runtime
conditions outside the manifest.

For temporal leakage and split chronology, continue to run the existing
row-level temporal audit. The training manifest complements those checks; it
does not replace them.
