"""Static Python and Jupyter pipeline analysis for leakage-risk review.

This module never executes project code or notebook cells. Its findings are
conservative static-analysis signals, not proof of model behavior.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any

from tradeguard.interprocedural import analyze_interprocedural_project

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox", "tests",
}
SCALER_FACTORIES = {
    "standardscaler", "minmaxscaler", "maxabsscaler", "robustscaler",
    "quantiletransformer", "powertransformer", "normalizer", "maxabs_scaler",
    "standard_scaler", "minmax_scaler", "robust_scaler", "simpleimputer",
    "knnimputer", "iterativeimputer", "onehotencoder", "ordinalencoder",
    "polynomialfeatures", "pca", "incrementalpca", "varianceThreshold".lower(),
}
PIPELINE_FACTORIES = {"pipeline", "make_pipeline", "columntransformer", "make_column_transformer"}
SPLIT_FUNCTIONS = {
    "train_test_split", "timeseriessplit", "stratifiedkfold", "kfold",
    "shuffle_split", "shufflesplit", "groupkfold", "stratifiedgroupsplit",
    "predefinedsplit", "purgedkfold", "combinatorialpurgedkfold",
}
FUTURE_METHODS = {"bfill", "backfill"}
FEATURE_TRANSFORM_METHODS = {
    "shift", "rolling", "diff", "pct_change", "resample", "merge", "join",
    "bfill", "backfill", "ffill", "fillna", "interpolate", "ewm",
    "expanding", "drop", "select", "to_numpy", "astype",
}
MAX_SOURCE_BYTES = 2_000_000
MAX_SOURCE_FILES = 2_000
MAX_DATA_FLOW_EDGES = 20_000


def _name(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _dotted(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return _name(node)


def _target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        result: list[str] = []
        for child in node.elts:
            result.extend(_target_names(child))
        return result
    return []


def _is_train_name(value: str) -> bool:
    return bool(re.search(r"(^|_)(train|training|tr)(_|$)", value.lower()))


def _is_negative_number(node: ast.AST) -> bool:
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))


def _magic_safe_source(source: str) -> str:
    """Comment notebook magics/shell escapes while preserving physical line count."""
    safe: list[str] = []
    for line in source.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            ending = "\n" if line.endswith(("\n", "\r")) else ""
            safe.append("# TradeGuard skipped notebook magic" + ending)
        else:
            safe.append(line)
    if source and not source.endswith(("\n", "\r")) and not safe:
        return source
    return "".join(safe)


def _read_python_document(path: Path) -> tuple[str, list[dict[str, int]], dict[str, Any]]:
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES:
        return "", [], {"readable": False, "reason": "source_size_limit", "size_bytes": len(raw)}
    source = raw.decode("utf-8-sig", errors="replace")
    lines = source.splitlines()
    line_map = [{"cell": 0, "source_line": i + 1} for i in range(len(lines))]
    return source, line_map, {"readable": True, "size_bytes": len(raw), "code_cells": 0}


def _read_notebook_document(path: Path) -> tuple[str, list[dict[str, int]], dict[str, Any]]:
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES:
        return "", [], {"readable": False, "reason": "notebook_size_limit", "size_bytes": len(raw)}
    notebook = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("Notebook must be a JSON object with a cells array")

    source_parts: list[str] = []
    line_map: list[dict[str, int]] = []
    code_cells = 0
    cell_parse_errors: list[dict[str, Any]] = []
    for cell_index, cell in enumerate(notebook["cells"]):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source_value = cell.get("source", "")
        if isinstance(source_value, list):
            source = "".join(str(part) for part in source_value)
        else:
            source = str(source_value)
        safe = _magic_safe_source(source)
        lines = safe.splitlines(keepends=True)
        try:
            ast.parse(safe, filename=f"{path}:cell-{cell_index}")
        except SyntaxError as exc:
            cell_parse_errors.append({
                "cell": cell_index,
                "source_line": exc.lineno,
                "offset": exc.offset,
                "message": exc.msg,
            })
            # Keep physical line positions stable, but prevent one invalid cell
            # from preventing AST analysis of subsequent independent cells.
            safe = "".join(
                "# TradeGuard skipped syntactically invalid notebook cell line\n"
                for _ in (lines or [""])
            )
            lines = safe.splitlines(keepends=True)
        source_parts.append(f"# TradeGuard notebook cell {cell_index}\n")
        line_map.append({"cell": cell_index, "source_line": 0})
        for line_number, line in enumerate(lines, start=1):
            source_parts.append(line)
            line_map.append({"cell": cell_index, "source_line": line_number})
        if not lines or not lines[-1].endswith(("\n", "\r")):
            source_parts.append("\n")
            line_map.append({"cell": cell_index, "source_line": len(lines) + 1})
        code_cells += 1
    return "".join(source_parts), line_map, {
        "readable": True,
        "size_bytes": len(raw),
        "code_cells": code_cells,
        "cell_parse_errors": cell_parse_errors,
    }


class _PipelineVisitor(ast.NodeVisitor):
    def __init__(self, *, line_map: list[dict[str, int]], target_column: str | None) -> None:
        self.line_map = line_map
        self.target_column = target_column
        self.scope_stack = ["module"]
        self.import_aliases: dict[str, str] = {}
        self.scaler_variables: set[str] = set()
        self.splitter_variables: set[str] = set()
        self.training_variables: dict[str, set[str]] = {}
        self.findings: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.split_events: list[dict[str, Any]] = []
        self.fit_events: list[dict[str, Any]] = []
        self.data_flow_edges: list[dict[str, Any]] = []
        self.data_flow_truncated = False

    @property
    def scope(self) -> str:
        return "::".join(self.scope_stack)

    def _location(self, line: int) -> dict[str, Any]:
        mapped = self.line_map[line - 1] if 0 < line <= len(self.line_map) else {}
        location: dict[str, Any] = {"line": line, "scope": self.scope}
        if "cell" in mapped:
            location["cell"] = mapped["cell"]
            location["cell_line"] = mapped.get("source_line")
        elif mapped.get("source_line"):
            location["source_line"] = mapped["source_line"]
        return location

    def _finding(self, rule: str, message: str, node: ast.AST, evidence: str, **extra: Any) -> None:
        line = int(getattr(node, "lineno", 1))
        self.findings.append({
            "rule": rule,
            "severity": "WARNING",
            "message": message,
            "evidence": evidence[:320],
            **self._location(line),
            **extra,
        })

    def _call_names(self, node: ast.AST) -> set[str]:
        names: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                raw = _dotted(child.func)
                leaf = _name(child.func).lower()
                resolved = self.import_aliases.get(leaf, leaf).lower()
                names.add(resolved)
                names.add(raw.lower())
        return names

    def _contains_transformer_factory(self, node: ast.AST) -> bool:
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                leaf = _name(child.func).lower()
                resolved = self.import_aliases.get(leaf, leaf).lower()
                if resolved in SCALER_FACTORIES or resolved in PIPELINE_FACTORIES:
                    return True
                if any(token in resolved for token in ("scaler", "transformer", "normalizer", "imputer")):
                    return True
        return False

    def _contains_split_call(self, node: ast.AST) -> bool:
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                leaf = _name(child.func).lower()
                resolved = self.import_aliases.get(leaf, leaf).lower()
                if resolved in SPLIT_FUNCTIONS or leaf in SPLIT_FUNCTIONS:
                    return True
        return False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.import_aliases[(alias.asname or alias.name).lower()] = alias.name.lower()
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self.import_aliases[bound.lower()] = alias.name.lower()
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope_stack.append(f"function:{node.name}")
        for child in node.body:
            self.visit(child)
        self.scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.scope_stack.append(f"async_function:{node.name}")
        for child in node.body:
            self.visit(child)
        self.scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope_stack.append(f"class:{node.name}")
        for child in node.body:
            self.visit(child)
        self.scope_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        target_names: list[str] = []
        for target in node.targets:
            target_names.extend(_target_names(target))
        call_names = self._call_names(node.value) if isinstance(node.value, ast.AST) else set()
        if self._contains_transformer_factory(node.value):
            self.scaler_variables.update(target_names)
        scope_training = self.training_variables.setdefault(self.scope, set())
        if any(name in SPLIT_FUNCTIONS for name in call_names):
            self.splitter_variables.update(target_names)
            split_factory = any(
                name == "train_test_split" or name.endswith(".train_test_split")
                for name in call_names
            )
            if split_factory:
                scope_training.update(target_names[::2])
        source_names = {
            child.id for child in ast.walk(node.value)
            if isinstance(child, ast.Name) and child.id not in target_names
        } if isinstance(node.value, ast.AST) else set()
        if source_names & scope_training:
            scope_training.update(target_names)

        operation_names = sorted({
            _dotted(child.func)
            for child in ast.walk(node.value)
            if isinstance(child, ast.Call)
        }) if isinstance(node.value, ast.AST) else []
        edge_line = int(getattr(node, "lineno", 1))
        if target_names and source_names:
            for output in target_names:
                for source_name in sorted(source_names):
                    if len(self.data_flow_edges) >= MAX_DATA_FLOW_EDGES:
                        self.data_flow_truncated = True
                        break
                    self.data_flow_edges.append({
                        "source": source_name,
                        "output": output,
                        "operations": operation_names[:12],
                        "line": edge_line,
                        "scope": self.scope,
                    })
                if self.data_flow_truncated:
                    break
        if self._contains_split_call(node.value):
            self.events.append({
                "kind": "split_assignment",
                "variables": target_names,
                **self._location(int(getattr(node, "lineno", 1))),
            })
        if isinstance(node.value, ast.AST):
            transform_calls = [
                _dotted(child.func)
                for child in ast.walk(node.value)
                if isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr.lower() in FEATURE_TRANSFORM_METHODS
            ]
            if transform_calls:
                source_names = sorted({
                    child.id for child in ast.walk(node.value)
                    if isinstance(child, ast.Name) and child.id not in target_names
                })
                self.events.append({
                    "kind": "feature_transform",
                    "outputs": target_names,
                    "operations": transform_calls,
                    "source_variables": source_names,
                    "expression": _dotted(node.value)[:320],
                    **self._location(int(getattr(node, "lineno", 1))),
                })
        if self.target_column:
            feature_target_names = {
                name.lower() for name in target_names
                if (
                    any(token in name.lower() for token in ("feature", "predictor", "input", "column", "x_"))
                    or name.lower() == "x"
                )
            }
            if feature_target_names:
                for child in ast.walk(node.value):
                    if isinstance(child, (ast.List, ast.Tuple, ast.Set)):
                        selected = [
                            str(item.value) for item in child.elts
                            if isinstance(item, ast.Constant) and isinstance(item.value, str)
                        ]
                        if self.target_column.lower() in {value.lower() for value in selected}:
                            self._finding(
                                "target_column_in_feature_selection",
                                "A configured target column appears in a literal feature selection.",
                                child,
                                _dotted(child),
                                target_column=self.target_column,
                            )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        names = _target_names(node.target)
        if node.value is not None and self._contains_transformer_factory(node.value):
            self.scaler_variables.update(names)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        leaf = _name(node.func).lower()
        resolved = self.import_aliases.get(leaf, leaf).lower()
        dotted = _dotted(node.func)
        line = int(getattr(node, "lineno", 1))

        if resolved in SPLIT_FUNCTIONS or leaf in SPLIT_FUNCTIONS:
            event = {
                "kind": "split",
                "splitter": dotted,
                "line": line,
                "scope": self.scope,
                "arguments": [_dotted(arg) for arg in node.args[:3]],
            }
            self.split_events.append(event)
            self.events.append(event)
            if resolved in {"train_test_split", "shufflesplit", "shuffle_split"}:
                shuffle_kw = next((kw.value for kw in node.keywords if kw.arg == "shuffle"), None)
                explicit_no_shuffle = isinstance(shuffle_kw, ast.Constant) and shuffle_kw.value is False
                should_warn = not explicit_no_shuffle
            elif resolved in {
                "kfold", "stratifiedkfold", "groupkfold", "stratifiedgroupsplit",
                "groupshufflesplit", "timeseriessplit",
            }:
                should_warn = resolved != "timeseriessplit"
            else:
                should_warn = False
            if should_warn:
                self._finding(
                    "non_temporal_splitter",
                    "This splitter can shuffle rows or does not itself guarantee chronological train/validation/test boundaries.",
                    node,
                    dotted,
                    splitter=dotted,
                )

        if isinstance(node.func, ast.Attribute):
            method = node.func.attr.lower()
            receiver = _dotted(node.func.value)
            receiver_leaf = _name(node.func.value).lower()
            known_transformer = (
                receiver_leaf in self.scaler_variables
                or any(token in receiver_leaf for token in ("scaler", "transformer", "preprocess", "normalizer", "imputer", "pipeline"))
            )
            if method in {"fit", "fit_transform"} and known_transformer:
                input_expr = _dotted(node.args[0]) if node.args else ""
                event = {
                    "kind": "transformer_fit",
                    "method": method,
                    "receiver": receiver,
                    "input": input_expr,
                    "line": line,
                    "scope": self.scope,
                    "is_fit_transform": method == "fit_transform",
                    "training_named_input": (
                    _is_train_name(input_expr.split(".")[0])
                    or input_expr.split(".")[0] in self.training_variables.get(self.scope, set())
                ) if input_expr else False,
                }
                self.fit_events.append(event)
                self.events.append(event)

            if method in FUTURE_METHODS:
                self._finding(
                    "future_backfill",
                    "Backfilling can populate an earlier feature row using a later observation.",
                    node,
                    dotted,
                )
            if method == "shift" and node.args and _is_negative_number(node.args[0]):
                self._finding(
                    "negative_shift",
                    "A negative shift moves later observations into the current row; confirm it is label-only and never an input feature.",
                    node,
                    dotted,
                )
            if method == "rolling":
                centered = any(
                    kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                if centered:
                    self._finding(
                        "centered_rolling",
                        "A centered rolling window can include future observations relative to its index.",
                        node,
                        dotted,
                    )

        self.generic_visit(node)


def _analyze_document(
    source: str,
    line_map: list[dict[str, int]],
    *,
    path: str,
    target_column: str | None,
) -> dict[str, Any]:
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return {
            "path": path,
            "status": "WARNING",
            "readable": True,
            "parse_error": {
                "message": exc.msg,
                "line": exc.lineno,
                "offset": exc.offset,
            },
            "findings": [],
            "events": [],
        }

    visitor = _PipelineVisitor(line_map=line_map, target_column=target_column)
    visitor.visit(tree)

    findings = visitor.findings
    for fit_event in visitor.fit_events:
        input_name = (fit_event.get("input") or "").split(".")[0]
        if fit_event["training_named_input"] or not input_name:
            continue
        same_scope_splits = [
            event for event in visitor.split_events
            if event.get("scope") == fit_event["scope"]
        ]
        later_split = any(event["line"] > fit_event["line"] for event in same_scope_splits)
        earlier_split = any(event["line"] < fit_event["line"] for event in same_scope_splits)
        if later_split:
            rule = "scaler_fit_before_split"
            message = (
                "A scaler/transformer is fitted before a split call in the same lexical scope. "
                "This may fit preprocessing statistics on validation/test observations."
            )
        elif earlier_split:
            rule = "scaler_fit_non_training_input"
            message = (
                "A scaler/transformer is fitted on an input whose name does not identify a training subset. "
                "Confirm that the argument contains training rows only."
            )
        else:
            rule = "scaler_fit_scope_unverified"
            message = (
                "A scaler/transformer is fitted on a non-training-specific input. "
                "The analyzer cannot establish the actual rows contained in this variable."
            )
        findings.append({
            "rule": rule,
            "severity": "WARNING",
            "message": message,
            "evidence": f'{fit_event["receiver"]}.{fit_event["method"]}({fit_event["input"]})',
            **visitor._location(fit_event["line"]),
            "input": fit_event["input"],
            "related_split_lines": [event["line"] for event in same_scope_splits],
        })



    if path.lower().endswith(".ipynb"):
        for finding in findings:
            location_line = finding.get("line")
            if isinstance(location_line, int) and 0 < location_line <= len(line_map):
                mapped = line_map[location_line - 1]
                if "cell" in mapped:
                    finding["cell"] = mapped["cell"]
                    finding["cell_line"] = mapped.get("source_line")

    findings.sort(key=lambda item: (item.get("line", 0), item["rule"]))
    return {
        "path": path,
        "status": "WARNING" if findings else "NOT RUN",
        "readable": True,
        "parse_error": None,
        "findings": findings,
        "events": sorted(visitor.events, key=lambda item: item.get("line", 0)),
        "data_flow": {
            "direct_edges": visitor.data_flow_edges,
            "edge_count": len(visitor.data_flow_edges),
            "truncated": visitor.data_flow_truncated,
            "scope": "direct AST assignment dependencies only; not runtime tensor lineage",
        },
        "feature_transform_events": [
            event for event in visitor.events if event.get("kind") == "feature_transform"
        ],
        "summary": {
            "split_calls": len(visitor.split_events),
            "transformer_fit_calls": len(visitor.fit_events),
            "scaler_variables_detected": sorted(visitor.scaler_variables),
            "training_variables_traced": sorted({
                name
                for scope_names in visitor.training_variables.values()
                for name in scope_names
            }),
        },
    }


def analyze_pipeline_project(
    folder: str | Path,
    *,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    max_files: int = MAX_SOURCE_FILES,
    max_file_bytes: int = MAX_SOURCE_BYTES,
) -> dict[str, Any]:
    """Analyze Python and notebook source without executing user code.

    Findings are warnings for human review. An empty finding set is NOT RUN at the
    project-safety level because static analysis cannot prove the absence of leakage.
    """
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        return {
            "status": "NOT RUN",
            "summary": "Project directory is unavailable.",
            "files_scanned": 0,
            "findings": [],
            "documents": [],
        }
    if max_files <= 0 or max_file_bytes <= 0:
        raise ValueError("max_files and max_file_bytes must be positive")

    paths: list[Path] = []
    walk_errors: list[str] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        base = Path(current)
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in IGNORED_DIRS and not (base / name).is_symlink()
        )
        for filename in sorted(filenames):
            candidate = base / filename
            if candidate.is_symlink() or candidate.suffix.lower() not in {".py", ".ipynb"}:
                continue
            paths.append(candidate)
            if len(paths) > max_files:
                break
        if len(paths) > max_files:
            break

    truncated = len(paths) > max_files
    paths = sorted(paths[:max_files], key=lambda item: str(item).lower())
    documents: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    for path in paths:
        relative = str(path.relative_to(root))
        try:
            raw_size = path.stat().st_size
            if raw_size > max_file_bytes:
                documents.append({
                    "path": relative,
                    "status": "NOT RUN",
                    "readable": False,
                    "reason": "source_size_limit",
                    "size_bytes": raw_size,
                    "findings": [],
                })
                continue
            if path.suffix.lower() == ".ipynb":
                source, line_map, metadata = _read_notebook_document(path)
            else:
                source, line_map, metadata = _read_python_document(path)
            if not metadata.get("readable"):
                documents.append({
                    "path": relative,
                    "status": "NOT RUN",
                    "findings": [],
                    **metadata,
                })
                continue
            report = _analyze_document(
                source,
                line_map,
                path=relative,
                target_column=target_column,
            )
            report.update(metadata)
            if metadata.get("cell_parse_errors"):
                report["status"] = "WARNING"
                report["parse_errors"] = metadata["cell_parse_errors"]
            documents.append(report)
            for finding in report.get("findings", []):
                all_findings.append({"file": relative, **finding})
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            documents.append({
                "path": relative,
                "status": "WARNING",
                "readable": False,
                "error": f"{type(exc).__name__}: {exc}",
                "findings": [],
            })

    target_feature_conflict = False
    if target_column and feature_columns is not None:
        target_feature_conflict = any(
            str(column).strip().lower() == target_column.strip().lower()
            for column in feature_columns
        )
        if target_feature_conflict:
            all_findings.append({
                "file": "tradeguard_audit.json",
                "rule": "target_in_configured_feature_columns",
                "severity": "WARNING",
                "message": "The configured target column is also listed as a model feature.",
                "target_column": target_column,
                "feature_columns": feature_columns,
            })

    interprocedural = analyze_interprocedural_project(
        root,
        max_files=min(max_files, 2_000),
        max_file_bytes=min(max_file_bytes, 2_000_000),
    )
    safe_fit_sites = {
        (str(item["file"]).replace("\\", "/"), int(item["line"]))
        for item in interprocedural.get("safe_fit_sites", [])
    }
    if safe_fit_sites:
        for document in documents:
            document_path = str(document.get("path", "")).replace("\\", "/")
            document["findings"] = [
                finding for finding in document.get("findings", [])
                if not (
                    finding.get("rule") == "scaler_fit_scope_unverified"
                    and (document_path, int(finding.get("line", -1))) in safe_fit_sites
                )
            ]
        all_findings = [
            finding for finding in all_findings
            if not (
                finding.get("rule") == "scaler_fit_scope_unverified"
                and (str(finding.get("file", "")).replace("\\", "/"), int(finding.get("line", -1))) in safe_fit_sites
            )
        ]
    all_findings.extend(interprocedural.get("findings", []))

    parse_errors = [
        {"file": item["path"], **item["parse_error"]}
        for item in documents if item.get("parse_error")
    ]
    for document in documents:
        for cell_error in document.get("cell_parse_errors", []):
            parse_errors.append({"file": document["path"], **cell_error})
    unreadable = sum(not item.get("readable", False) for item in documents)
    analyzed_count = sum(bool(item.get("readable")) and item.get("parse_error") is None for item in documents)
    return {
        "status": "WARNING" if all_findings or parse_errors or unreadable or truncated else ("NOT RUN" if not all_findings else "PASS"),
        "summary": (
            "Potential pipeline leakage or unsafe temporal preprocessing patterns were found. "
            "Review the source evidence; static findings are not proof of runtime behavior."
            if all_findings else
            "Source analysis completed without a configured finding. This is not proof that the training pipeline is leakage-free."
        ),
        "files_available": len(paths) if not truncated else f">{max_files}",
        "files_scanned": len(documents),
        "documents_analyzed": analyzed_count,
        "python_files_scanned": sum(item["path"].endswith(".py") for item in documents),
        "notebooks_scanned": sum(item["path"].endswith(".ipynb") for item in documents),
        "unreadable_files": unreadable,
        "parse_errors": parse_errors,
        "scan_truncated": truncated,
        "max_file_bytes": max_file_bytes,
        "target_column": target_column,
        "feature_columns_configured": feature_columns is not None,
        "target_feature_conflict": target_feature_conflict,
        "finding_count": len(all_findings),
        "findings": all_findings,
        "documents": documents,
        "interprocedural": interprocedural,
        "walk_errors": walk_errors,
        "execution_policy": "Source and notebook code are parsed but never executed.",
        "scope_limit": (
            "AST analysis does not execute code, resolve dynamic imports, inspect runtime tensor contents, "
            "or prove which rows reach fit/transform calls. Findings are conservative warnings."
        ),
    }
