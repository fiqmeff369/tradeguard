"""Secure loopback bridge for the TradeGuard universal Python audit engine."""
from __future__ import annotations
import argparse, json, os, stat, tempfile, zipfile
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO\nfrom itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, urlparse
import pandas as pd
from tradeguard.dataset_formats import available_dataset_formats, inspect_dataset_file, iter_dataset_records, registered_dataset_extensions
from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.onnx_tools import inspect_onnx
from tradeguard.project_audit import run_quick_audit
from tradeguard.training import audit_training_manifest

DEFAULT_ORIGINS=("https://fiqmeff369.github.io","http://localhost:5500","http://127.0.0.1:5500")
MAX_CSV_BYTES=50*1024*1024
MAX_DATASET_BYTES=250*1024*1024
MAX_ONNX_BYTES=200*1024*1024
MAX_PROJECT_ZIP_BYTES=500*1024*1024
MAX_PROJECT_EXPANDED_BYTES=1024*1024*1024
MAX_PROJECT_FILES=10_000
MAX_COMPRESSION_RATIO=1_000

def _json_bytes(payload:dict[str,Any])->bytes:
    return json.dumps(payload,ensure_ascii=False,default=str).encode("utf-8")

def _safe_extract_project(raw:bytes,destination:Path)->Path:
    """Extract ZIP files with traversal, symlink, file-count and zip-bomb guards."""
    try: archive=zipfile.ZipFile(BytesIO(raw))
    except zipfile.BadZipFile as exc: raise ValueError("Project upload must be a valid ZIP archive.") from exc
    with archive:
        entries=archive.infolist()
        if len(entries)>MAX_PROJECT_FILES: raise ValueError(f"Project archive exceeds {MAX_PROJECT_FILES} entries.")
        if sum(item.file_size for item in entries)>MAX_PROJECT_EXPANDED_BYTES: raise ValueError("Expanded project archive exceeds 1 GiB.")
        root=destination.resolve()
        for item in entries:
            name=item.filename.replace("\\","/")
            relative=PurePosixPath(name)
            if relative.is_absolute() or not relative.parts or any(p in ("..","") for p in relative.parts):
                raise ValueError(f"Unsafe archive path: {item.filename!r}")
            mode=(item.external_attr>>16)&0xFFFF
            if stat.S_ISLNK(mode): raise ValueError(f"Archive symlinks are not accepted: {item.filename!r}")
            if item.file_size and item.compress_size==0: raise ValueError("Invalid compressed archive entry.")
            if item.compress_size and item.file_size/item.compress_size>MAX_COMPRESSION_RATIO:
                raise ValueError("Archive entry has an unsafe compression ratio.")
            target=(root/Path(*relative.parts)).resolve()
            if target!=root and root not in target.parents: raise ValueError(f"Unsafe archive path: {item.filename!r}")
            if item.is_dir(): target.mkdir(parents=True,exist_ok=True); continue
            target.parent.mkdir(parents=True,exist_ok=True)
            written=0
            with archive.open(item,"r") as source,target.open("wb") as output:
                while True:
                    chunk=source.read(1024*1024)
                    if not chunk: break
                    written+=len(chunk)
                    if written>item.file_size or written>MAX_PROJECT_EXPANDED_BYTES: raise ValueError("Archive entry exceeded declared safe size.")
                    output.write(chunk)
            if written!=item.file_size: raise ValueError(f"Archive entry size mismatch: {item.filename!r}")
    children=list(destination.iterdir())
    return children[0] if len(children)==1 and children[0].is_dir() else destination

def make_handler(allowed_origins:set[str]):
    class Handler(BaseHTTPRequestHandler):
        server_version="TradeGuardLocalConnector/0.2"
        def _request_allowed(self)->bool:
            host=self.headers.get("Host","").rsplit(":",1)[0].strip("[]").lower()
            origin=self.headers.get("Origin")
            if host not in {"127.0.0.1","localhost","::1"}:
                self._send(403,{"error":"Host header is not a loopback address."},cors=False); return False
            if origin is not None and origin not in allowed_origins:
                self._send(403,{"error":"Browser origin is not allowed."},cors=False); return False
            return True
        def _send(self,status:int,payload:dict[str,Any],*,cors:bool=True)->None:
            body=_json_bytes(payload); self.send_response(status)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            origin=self.headers.get("Origin")
            if cors and origin in allowed_origins:
                self.send_header("Access-Control-Allow-Origin",origin); self.send_header("Vary","Origin")
            self.end_headers(); self.wfile.write(body)
        def do_OPTIONS(self)->None:
            if not self._request_allowed(): return
            self.send_response(204); self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers","Content-Type"); self.send_header("Access-Control-Max-Age","600")
            if self.headers.get("Access-Control-Request-Private-Network") == "true": self.send_header("Access-Control-Allow-Private-Network","true")
            origin=self.headers.get("Origin")
            if origin: self.send_header("Access-Control-Allow-Origin",origin); self.send_header("Vary","Origin")
            self.end_headers()
        def do_GET(self)->None:
            if not self._request_allowed(): return
            if urlparse(self.path).path!="/health": self._send(404,{"error":"Endpoint not found."}); return
            self._send(200,{"ok":True,"service":"TradeGuard Local Connector","version":"0.2.0",
                "capabilities":["dataset-inspection:"+",".join(available_dataset_formats()),"ohlcv-csv","mtf-csv","onnx-inspection","project-audit-zip","training-manifest-audit"],
                "dataset_extensions":list(registered_dataset_extensions()),"execution_policy":"Uploaded project code is never executed."})
        def do_POST(self)->None:
            if not self._request_allowed(): return
            parsed=urlparse(self.path)
            limits={"/v1/audit/ohlcv":MAX_CSV_BYTES,"/v1/audit/mtf":MAX_CSV_BYTES,
                "/v1/inspect/dataset":MAX_DATASET_BYTES,"/v1/inspect/onnx":MAX_ONNX_BYTES,
                "/v1/audit/project":MAX_PROJECT_ZIP_BYTES}
            limit=limits.get(parsed.path)
            if limit is None: self._send(404,{"error":"Endpoint not found."}); return
            try: length=int(self.headers.get("Content-Length",""))
            except ValueError: self._send(411,{"error":"Content-Length is required."}); return
            if length<1 or length>limit: self._send(413,{"error":f"Upload must be between 1 byte and {limit} bytes."}); return
            binary=parsed.path in {"/v1/inspect/onnx","/v1/inspect/dataset","/v1/audit/project"}
            expected="application/octet-stream" if binary else "text/csv"
            if self.headers.get_content_type() not in {expected,"application/octet-stream"}:
                self._send(415,{"error":f"Content-Type must be {expected}."}); return
            raw=self.rfile.read(length)
            if len(raw)!=length: self._send(400,{"error":"Incomplete request body."}); return
            params=parse_qs(parsed.query,keep_blank_values=True)
            one=lambda key,default="":params.get(key,[default])[0]
            try:
                if parsed.path=="/v1/audit/ohlcv":
                    frame=pd.read_csv(BytesIO(raw))
                    report=validate_ohlcv(frame,timestamp_col=one("timestamp_col","time"),open_col=one("open_col","open"),
                        high_col=one("high_col","high"),low_col=one("low_col","low"),close_col=one("close_col","close"),
                        volume_col=one("volume_col","volume") or None,expected_interval=one("expected_interval") or None)
                    self._send(200,{"status":"PASS" if report.passed else "FAIL","audit":"ohlcv","report":report.to_dict()}); return
                if parsed.path=="/v1/audit/mtf":
                    frame=pd.read_csv(BytesIO(raw)); sources=[v.strip() for v in one("source_time_cols").split(",") if v.strip()]
                    if not sources: self._send(400,{"error":"At least one source_time_cols value is required."}); return
                    report=validate_mtf_alignment(frame,decision_time_col=one("decision_time_col","decision_time"),source_time_cols=sources)
                    self._send(200,{"status":"PASS" if report.passed else "FAIL","audit":"mtf","report":report.to_dict()}); return
                if parsed.path=="/v1/inspect/dataset":
                    suffix=Path(one("filename","dataset.csv")).suffix.lower()
                    if suffix not in registered_dataset_extensions():
                        self._send(415,{"error":f"Unsupported dataset extension {suffix!r}.","supported_extensions":list(registered_dataset_extensions())}); return
                    options={}
                    if one("table"): options["table"]=one("table")
                    if one("group"): options["group"]=one("group")
                    if one("batch_size"): options["batch_size"]=int(one("batch_size"))
                    with tempfile.TemporaryDirectory(prefix="tradeguard-dataset-") as folder:
                        path=Path(folder)/("uploaded"+suffix); path.write_bytes(raw)
                        info=inspect_dataset_file(path,options=options); sample=list(islice(iter_dataset_records(path,options=options),5))
                    self._send(200,{"status":"INSPECTED","audit":"dataset-inspection","report":{
                        "format":info.format,"columns":list(info.columns),"row_count":info.row_count,"sample_records":sample,
                        "optional_dependencies":{"parquet":"tradeguard-toolkit[arrow]","feather":"tradeguard-toolkit[arrow]",
                            "arrow":"tradeguard-toolkit[arrow]","hdf5":"tradeguard-toolkit[hdf5]"}}}); return
                if parsed.path=="/v1/inspect/onnx":
                    with tempfile.TemporaryDirectory(prefix="tradeguard-onnx-") as folder:
                        path=Path(folder)/"uploaded.onnx"; path.write_bytes(raw); info=inspect_onnx(str(path))
                    self._send(200,{"status":"INSPECTED","audit":"onnx-inspection","report":info}); return
                if parsed.path=="/v1/audit/project":
                    with tempfile.TemporaryDirectory(prefix="tradeguard-project-") as folder:
                        root=_safe_extract_project(raw,Path(folder)/"project")
                        project_report=run_quick_audit(root)
                        manifest=root/"artifacts"/"tradeguard_training_manifest.json"
                        provenance=audit_training_manifest(root) if manifest.is_file() else {
                            "status":"NOT_VERIFIABLE","summary":"No TradeGuard training manifest was found.",
                            "checks":{"manifest_presence":"NOT_VERIFIABLE"},"errors":[],
                            "warnings":["Use the generic TrainingRun API and framework adapters to record auditable training evidence."]}
                        try:
                            manifest_payload=json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
                        except (OSError,json.JSONDecodeError):
                            manifest_payload={}
                        fit_operations=manifest_payload.get("fit_operations", [])
                        if not isinstance(fit_operations,list): fit_operations=[]
                        framework_evidence=sorted({str(item.get("framework")) for item in fit_operations if isinstance(item, dict) and item.get("framework")})
                        statuses={project_report["overall_status"],provenance.get("status","NOT_VERIFIABLE")}
                        combined_status="FAIL" if "FAIL" in statuses else ("WARNING" if "WARNING" in statuses else ("REVIEW" if "NOT_VERIFIABLE" in statuses or "REVIEW" in statuses else "PASS"))
                        project_report["project_path"]=root.name
                        payload={"status":combined_status,"audit":"project-and-training-provenance",
                            "report":{"project_audit":project_report,"training_provenance":provenance,"frameworks_recorded_in_manifest":framework_evidence,
                                "provenance_note":"Framework adapters (PyTorch, TensorFlow/Keras, scikit-learn, XGBoost, LightGBM, CatBoost, Lightning and Hugging Face) record actual calls only when the project uses TradeGuard wrappers. Static scanning cannot prove instrumentation."}}
                    self._send(200,payload); return
            except (UnicodeDecodeError,pd.errors.ParserError,ValueError,RuntimeError,OSError,KeyError,ImportError,zipfile.BadZipFile) as exc:
                self._send(400,{"error":f"{type(exc).__name__}: {exc}"})
        def log_message(self,fmt:str,*args:Any)->None:
            print("TradeGuard connector:",fmt%args)
    return Handler

def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description="Run the local TradeGuard web connector.")
    parser.add_argument("--host",default="127.0.0.1",help="Loopback address only.")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--origins",default=os.environ.get("TRADEGUARD_WEB_ORIGINS",",".join(DEFAULT_ORIGINS)))
    args=parser.parse_args(argv)
    if args.host not in ("127.0.0.1","localhost","::1"): parser.error("For security, the connector may only bind to loopback addresses.")
    server=ThreadingHTTPServer((args.host,args.port),make_handler({v.strip() for v in args.origins.split(",") if v.strip()}))
    print(f"TradeGuard Local Connector listening on http://{args.host}:{args.port}")
    print("Keep this terminal open while using TradeGuard Web. Press Ctrl+C to stop.")
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nTradeGuard connector stopped.")
    finally: server.server_close()
    return 0

if __name__=="__main__": raise SystemExit(main())
