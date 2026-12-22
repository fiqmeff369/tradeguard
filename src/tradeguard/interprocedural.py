"""Conservative interprocedural taint summaries for training pipelines.

This analyzer parses project Python/notebook source only. It never imports or
executes project code. It tracks train_test_split provenance through function
parameters, return values, simple assignments and project-local imports.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox", "tests",
}
MAX_FILES = 2_000
MAX_BYTES = 2_000_000
MAX_TOTAL_SOURCE_BYTES = 100_000_000
MAX_CALL_EDGES = 20_000
TRAIN = "TRAIN_SPLIT"
NONTRAIN = "NON_TRAIN_SPLIT"
SCALER_TOKENS = ("scaler", "transformer", "preprocess", "normalizer", "imputer", "pipeline")


def _module_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _read_source(path: Path) -> str:
    if path.suffix.lower() == ".ipynb":
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
        chunks: list[str] = []
        for cell in notebook.get("cells", []):
            if not isinstance(cell, dict) or cell.get("cell_type") != "code":
                continue
            value = cell.get("source", "")
            source = "".join(value) if isinstance(value, list) else str(value)
            chunks.append("\n".join(
                "" if line.lstrip().startswith(("%", "!")) else line
                for line in source.splitlines()
            ))
        return "\n\n".join(chunks)
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        result: list[str] = []
        for child in node.elts:
            result.extend(_target_names(child))
        return result
    return []


def _leaf(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _dotted(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return _leaf(node)


def _return_parts(node: ast.AST | None) -> list[ast.AST]:
    if node is None:
        return []
    if isinstance(node, (ast.Tuple, ast.List)):
        return list(node.elts)
    return [node]


def _relative_import(module_name: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    package = module_name if module_name.endswith(".__init__") else module_name.rpartition(".")[0]
    parts = [part for part in package.split(".") if part]
    remove = max(0, node.level - 1)
    if remove:
        parts = parts[:-remove]
    if node.module:
        parts.extend(node.module.split("."))
    return ".".join(parts)


def _collect_functions(tree: ast.Module, module: str) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[f"{module}.{statement.name}"] = statement
        elif isinstance(statement, ast.ClassDef):
            for member in statement.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions[f"{module}.{statement.name}.{member.name}"] = member
    return functions


def _imports(tree: ast.Module, module: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            imported_module = _relative_import(module, statement)
            for alias in statement.names:
                local = alias.asname or alias.name
                result[local] = f"{imported_module}.{alias.name}" if imported_module else alias.name
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                local = alias.asname or alias.name.split(".")[0]
                result[local] = alias.name if alias.asname else local
    return result


def _resolve_call(node: ast.Call, module: str, imports: dict[str, str]) -> str:
    if isinstance(node.func, ast.Name):
        name = node.func.id
        return imports.get(name, f"{module}.{name}")
    if isinstance(node.func, ast.Attribute):
        dotted = _dotted(node.func)
        first, _, rest = dotted.partition(".")
        if first in imports:
            base = imports[first]
            return f"{base}.{rest}" if rest else base
        return f"{module}.{dotted}"
    return ""


def _map_origins(origins: set[str], args: list[ast.AST], env: dict[str, set[str]], module: str, imports: dict[str, str], summaries: dict[str, dict[str, Any]]) -> set[str]:
    mapped: set[str] = set()
    for origin in origins:
        if origin in {TRAIN, NONTRAIN}:
            mapped.add(origin)
        elif origin.startswith("P:"):
            try:
                index = int(origin[2:])
            except ValueError:
                continue
            if index < len(args):
                mapped.update(_expr_taint(args[index], env, module, imports, summaries))
    return mapped


def _expr_taint(node: ast.AST | None, env: dict[str, set[str]], module: str, imports: dict[str, str], summaries: dict[str, dict[str, Any]]) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return set(env.get(node.id, set()))
    if isinstance(node, ast.Call):
        target = _resolve_call(node, module, imports)
        summary = summaries.get(target)
        if summary:
            combined: set[str] = set()
            for origins in summary.get("returns", []):
                combined.update(_map_origins(origins, list(node.args), env, module, imports, summaries))
            if combined:
                return combined
        combined = set()
        for child in node.args:
            combined.update(_expr_taint(child, env, module, imports, summaries))
        for keyword in node.keywords:
            combined.update(_expr_taint(keyword.value, env, module, imports, summaries))
        if isinstance(node.func, ast.Attribute):
            combined.update(_expr_taint(node.func.value, env, module, imports, summaries))
        return combined
    combined: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.expr):
            combined.update(_expr_taint(child, env, module, imports, summaries))
    return combined


class _BlockFlow:
    def __init__(
        self,
        *,
        module: str,
        path: str,
        imports: dict[str, str],
        summaries: dict[str, dict[str, Any]],
        parameters: list[str] | None = None,
        scope: str = "module",
        top_level: bool = False,
    ) -> None:
        self.module = module
        self.path = path
        self.imports = imports
        self.summaries = summaries
        self.scope = scope
        self.top_level = top_level
        self.env: dict[str, set[str]] = {
            name: {f"P:{index}"} for index, name in enumerate(parameters or [])
        }
        self.scalers: set[str] = set()
        self.return_values: list[list[set[str]]] = []
        self.fit_origins: set[str] = set()
        self.fit_sites: list[dict[str, Any]] = []
        self.call_events: list[dict[str, Any]] = []
        self.call_edges: list[dict[str, Any]] = []

    def _call_nodes(self, node: ast.AST) -> list[ast.Call]:
        return [child for child in ast.walk(node) if isinstance(child, ast.Call)]

    def _is_split(self, call: ast.Call) -> bool:
        target = _resolve_call(call, self.module, self.imports).lower()
        leaf = _leaf(call.func).lower()
        return leaf == "train_test_split" or target.endswith(".train_test_split")

    def _is_transformer_factory(self, node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Call)
            and any(token in _resolve_call(child, self.module, self.imports).lower()
                    or token in _leaf(child.func).lower()
                    for token in SCALER_TOKENS)
            for child in ast.walk(node)
        )

    def _record_calls(self, node: ast.AST) -> None:
        for call in self._call_nodes(node):
            target = _resolve_call(call, self.module, self.imports)
            if target in self.summaries:
                summary = self.summaries[target]
                mapped_fit = _map_origins(
                    set(summary.get("fit_origins", set())),
                    list(call.args), self.env, self.module, self.imports, self.summaries,
                )
                if summary.get("fit_origins"):
                    self.fit_origins.update(mapped_fit)
                    self.fit_sites.extend(summary.get("fit_sites", []))
                    if self.top_level:
                        self.call_events.append({
                            "file": self.path,
                            "target": target,
                            "line": int(getattr(call, "lineno", 1)),
                            "arguments": [_dotted(arg) for arg in call.args],
                            "fit_origins": sorted(mapped_fit),
                            "fit_sites": summary.get("fit_sites", []),
                        })
                if len(self.call_edges) < MAX_CALL_EDGES:
                    self.call_edges.append({
                        "caller": self.scope,
                        "callee": target,
                        "line": int(getattr(call, "lineno", 1)),
                        "file": self.path,
                    })

            if isinstance(call.func, ast.Attribute):
                method = call.func.attr.lower()
                receiver = _dotted(call.func.value).lower()
                receiver_leaf = _leaf(call.func.value).lower()
                known = (
                    receiver_leaf in self.scalers
                    or any(token in receiver for token in SCALER_TOKENS)
                )
                if method in {"fit", "fit_transform"} and known:
                    input_node = call.args[0] if call.args else None
                    input_origins = _expr_taint(
                        input_node, self.env, self.module, self.imports, self.summaries
                    )
                    self.fit_origins.update(input_origins)
                    self.fit_sites.append({
                        "file": self.path,
                        "line": int(getattr(call, "lineno", 1)),
                        "scope": self.scope,
                        "receiver": receiver,
                        "method": method,
                        "input": _dotted(input_node) if input_node is not None else "",
                    })

    def _assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        target_names: list[str] = []
        for target in targets:
            target_names.extend(_target_names(target))
        value = node.value
        if value is None:
            return
        if self._is_transformer_factory(value):
            self.scalers.update(target_names)
        self._record_calls(value)

        if isinstance(value, ast.Call) and self._is_split(value):
            parts = [{TRAIN} if index % 2 == 0 else {NONTRAIN} for index in range(len(target_names))]
        elif isinstance(value, (ast.Tuple, ast.List)):
            parts = [
                _expr_taint(part, self.env, self.module, self.imports, self.summaries)
                for part in value.elts
            ]
        elif isinstance(value, ast.Call):
            summary = self.summaries.get(_resolve_call(value, self.module, self.imports))
            if summary and summary.get("returns"):
                parts = [
                    _map_origins(set(origins), list(value.args), self.env, self.module, self.imports, self.summaries)
                    for origins in summary["returns"]
                ]
            else:
                parts = [_expr_taint(value, self.env, self.module, self.imports, self.summaries)]
        else:
            parts = [_expr_taint(value, self.env, self.module, self.imports, self.summaries)]

        if len(targets) == 1 and isinstance(targets[0], (ast.Tuple, ast.List)):
            names = _target_names(targets[0])
            for index, name in enumerate(names):
                self.env[name] = set(parts[index]) if index < len(parts) else set()
        else:
            assigned = set().union(*parts) if parts else set()
            for name in target_names:
                self.env[name] = set(assigned)

    def _visit_statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            self._assign(statement)
            return
        if isinstance(statement, ast.Return):
            self._record_calls(statement)
            self.return_values.append([
                _expr_taint(part, self.env, self.module, self.imports, self.summaries)
                for part in _return_parts(statement.value)
            ])
            return
        if isinstance(statement, ast.If):
            self._record_calls(statement.test)
            before = {key: set(value) for key, value in self.env.items()}
            for child in statement.body:
                self._visit_statement(child)
            body_env = {key: set(value) for key, value in self.env.items()}
            self.env = {key: set(value) for key, value in before.items()}
            for child in statement.orelse:
                self._visit_statement(child)
            else_env = self.env
            self.env = {
                key: set(body_env.get(key, set())) | set(else_env.get(key, set()))
                for key in set(body_env) | set(else_env)
            }
            return
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            self._record_calls(statement.iter if isinstance(statement, (ast.For, ast.AsyncFor)) else statement.test)
            for child in statement.body + statement.orelse:
                self._visit_statement(child)
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self._record_calls(item.context_expr)
            for child in statement.body:
                self._visit_statement(child)
            return
        if isinstance(statement, ast.Try):
            for child in statement.body + statement.orelse + statement.finalbody:
                self._visit_statement(child)
            for handler in statement.handlers:
                for child in handler.body:
                    self._visit_statement(child)
            return
        self._record_calls(statement)

    def run(self, statements: list[ast.stmt]) -> dict[str, Any]:
        for statement in statements:
            self._visit_statement(statement)
        width = max((len(value) for value in self.return_values), default=0)
        returns = [set() for _ in range(width)]
        for returned in self.return_values:
            for index, origins in enumerate(returned):
                returns[index].update(origins)
        return {
            "returns": returns,
            "fit_origins": set(self.fit_origins),
            "fit_sites": self.fit_sites,
            "call_events": self.call_events,
            "call_edges": self.call_edges,
        }


def analyze_interprocedural_project(
    folder: str | Path,
    *,
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_BYTES,
    max_total_source_bytes: int = MAX_TOTAL_SOURCE_BYTES,
    max_iterations: int = 12,
) -> dict[str, Any]:
    """Build bounded project-local function summaries and trace split provenance."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        return {
            "status": "NOT RUN", "files_scanned": 0, "functions_analyzed": 0,
            "findings": [], "safe_fit_sites": [], "call_edges": [],
        }
    if (
        max_files <= 0 or max_file_bytes <= 0
        or max_total_source_bytes <= 0 or max_iterations <= 0
    ):
        raise ValueError("Interprocedural analysis limits must be positive")

    paths: list[Path] = []
    truncated = False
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
                truncated = True
                break
        if truncated:
            break
    paths = sorted(paths[:max_files], key=lambda item: str(item).lower())

    modules: dict[str, dict[str, Any]] = {}
    functions: dict[str, tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    parse_errors: list[dict[str, Any]] = []
    total_source_bytes = 0
    for path in paths:
        relative = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
            if size > max_file_bytes:
                parse_errors.append({"file": relative, "reason": "source_size_limit", "size_bytes": size})
                continue
            if total_source_bytes + size > max_total_source_bytes:
                parse_errors.append({
                    "file": relative,
                    "reason": "project_source_size_limit",
                    "size_bytes": size,
                    "total_source_bytes_before_skip": total_source_bytes,
                    "max_total_source_bytes": max_total_source_bytes,
                })
                truncated = True
                break
            total_source_bytes += size
            source = _read_source(path)
            tree = ast.parse(source, filename=relative)
            module = _module_name(path, root)
            imports = _imports(tree, module)
            modules[module] = {
                "tree": tree, "path": relative, "imports": imports,
                "statements": tree.body,
            }
            for key, function in _collect_functions(tree, module).items():
                functions[key] = (module, relative, function)
        except (OSError, UnicodeError, json.JSONDecodeError, SyntaxError, ValueError) as exc:
            parse_errors.append({
                "file": relative,
                "reason": f"{type(exc).__name__}: {exc}",
            })

    summaries: dict[str, dict[str, Any]] = {}
    for key in functions:
        summaries[key] = {"returns": [], "fit_origins": set(), "fit_sites": []}

    iterations = 0
    changed = False
    for iteration in range(max_iterations):
        iterations = iteration + 1
        changed = False
        updated: dict[str, dict[str, Any]] = {}
        for key, (module, relative, function) in functions.items():
            imports = modules[module]["imports"]
            args = function.args.posonlyargs + function.args.args
            if function.args.vararg:
                args = args + [function.args.vararg]
            flow = _BlockFlow(
                module=module, path=relative, imports=imports, summaries=summaries,
                parameters=[arg.arg for arg in args], scope=key,
            )
            summary = flow.run(function.body)
            updated[key] = summary
            previous = summaries.get(key, {})
            stable = (
                previous.get("returns", []) == summary["returns"]
                and previous.get("fit_origins", set()) == summary["fit_origins"]
                and previous.get("fit_sites", []) == summary["fit_sites"]
            )
            if not stable:
                changed = True
        summaries.update(updated)
        if not changed:
            break

    findings: list[dict[str, Any]] = []
    safe_fit_sites: set[tuple[str, int]] = set()
    call_edges: list[dict[str, Any]] = []
    call_edges_truncated = False
    top_level_events: list[dict[str, Any]] = []
    for summary in summaries.values():
        for edge in summary.get("call_edges", []):
            if len(call_edges) >= MAX_CALL_EDGES:
                call_edges_truncated = True
                break
            call_edges.append(edge)
        if call_edges_truncated:
            break
    for module, details in modules.items():
        flow = _BlockFlow(
            module=module, path=details["path"], imports=details["imports"],
            summaries=summaries, scope=f"module:{module}", top_level=True,
        )
        result = flow.run(details["statements"])
        top_level_events.extend(result["call_events"])
        for edge in result["call_edges"]:
            if len(call_edges) >= MAX_CALL_EDGES:
                call_edges_truncated = True
                break
            call_edges.append(edge)

    for event in top_level_events:
        origins = set(event.get("fit_origins", []))
        has_training = TRAIN in origins
        has_nontraining = NONTRAIN in origins
        if has_training and not has_nontraining:
            for site in event.get("fit_sites", []):
                safe_fit_sites.add((site["file"], int(site["line"])))
            continue
        findings.append({
            "file": event.get("file", "project"),
            "rule": "interprocedural_scaler_fit_unverified",
            "severity": "WARNING",
            "message": (
                "A project-local helper fits a scaler/transformer on data whose training-only row provenance "
                "cannot be established across this function call."
            ),
            "line": event["line"],
            "scope": "module call site",
            "callee": event["target"],
            "input_arguments": event["arguments"],
            "fit_sites": event.get("fit_sites", []),
            "argument_origins": sorted(origins),
        })

    findings.sort(key=lambda item: (item.get("file", ""), item.get("line", 0), item["rule"]))
    return {
        "status": "WARNING" if findings or parse_errors or truncated or call_edges_truncated or changed else "NOT RUN",
        "files_scanned": len(modules),
        "functions_analyzed": len(functions),
        "source_bytes_analyzed": total_source_bytes,
        "max_total_source_bytes": max_total_source_bytes,
        "function_summaries": {
            key: {
                "return_origins": [sorted(value) for value in summary.get("returns", [])],
                "fit_input_origins": sorted(summary.get("fit_origins", set())),
                "fit_sites": summary.get("fit_sites", []),
            }
            for key, summary in summaries.items()
        },
        "fixed_point_iterations": iterations,
        "fixed_point_converged": not changed,
        "parse_errors": parse_errors,
        "scan_truncated": truncated,
        "call_edge_count": len(call_edges),
        "call_edges": call_edges,
        "call_edges_truncated": call_edges_truncated,
        "findings": findings,
        "safe_fit_sites": [
            {"file": path, "line": line}
            for path, line in sorted(safe_fit_sites)
        ],
        "method": (
            "bounded AST function summaries; train_test_split output provenance flows through "
            "project-local function parameters, return values and direct assignments"
        ),
        "scope_limit": (
            "Static summaries do not execute code and cannot resolve dynamic dispatch, reflection, runtime "
            "monkey-patching, arbitrary container mutation, tensor row contents, or every branch/path condition. "
            "Imported helpers are resolved only when their source module is inside the scanned project."
        ),
    }
