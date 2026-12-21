"""TradeGuard Studio: a local GUI for trading-system validation."""
from __future__ import annotations
import hashlib, html, io, json, tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import streamlit as st
from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip
from tradeguard.onnx_tools import compare_outputs, inspect_onnx, run_onnx

st.set_page_config(page_title="TradeGuard Studio", page_icon="📊", layout="wide")
st.markdown("""
<style>
:root{--ink:#18241e;--muted:#6b766f;--paper:#f3f5f1;--line:#dfe5de;--green:#285b48}
html,body,[class*="css"]{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
.stApp{background:var(--paper);color:var(--ink)}
[data-testid="stSidebar"]{background:#1c2923;border-right:1px solid #34453c}
[data-testid="stSidebar"] *{color:#e7eee9}
[data-testid="stSidebar"] hr{border-color:#3a4a42}
.block-container{max-width:1360px;padding-top:2.15rem;padding-bottom:3rem}
.brand{font-size:1.48rem;font-weight:800;letter-spacing:-.065em;color:#f4f7f4}
.brand small{display:block;margin-top:.22rem;color:#9eafa5;font-size:.65rem;font-weight:500;letter-spacing:.15em;text-transform:uppercase}
.eyebrow{font:500 .7rem ui-monospace,Consolas,monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--green);margin-bottom:.55rem}
.page-title{font-size:clamp(2rem,3vw,2.65rem);font-weight:800;letter-spacing:-.065em;line-height:1.1;margin:0;color:var(--ink)}
.deck{font-size:.98rem;line-height:1.65;color:var(--muted);max-width:790px;margin:.55rem 0 1.6rem}
.section{font-size:1.08rem;font-weight:750;letter-spacing:-.025em;margin:.35rem 0;color:var(--ink)}
.caption{font-size:.82rem;color:var(--muted);margin:.12rem 0 .8rem}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:9px;padding:.8rem .95rem}
[data-testid="stMetricLabel"] p{color:var(--muted);font-size:.76rem}
.stButton>button,.stDownloadButton>button{background:var(--green);color:#fff;border:1px solid var(--green);border-radius:6px;font-weight:600;min-height:2.55rem}
.stButton>button:hover,.stDownloadButton>button:hover{background:#1d4938;color:#fff;border-color:#1d4938}
[data-testid="stFileUploader"] section{background:#fff;border:1px dashed #bdc9bf;border-radius:8px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px}
.status{display:inline-block;padding:.25rem .55rem;border-radius:4px;font:500 .7rem ui-monospace,Consolas,monospace;letter-spacing:.08em}
.pass,.positive{color:#245b48;background:#e8f0eb}.fail,.negative{color:#983d37;background:#f8eae8}.warn{color:#88601f;background:#f7f0e2}
footer,#MainMenu{visibility:hidden}
</style>
""", unsafe_allow_html=True)

if "audit_records" not in st.session_state: st.session_state.audit_records=[]

def record(title: str, payload: dict[str,Any], status: str) -> None:
    st.session_state.audit_records.insert(0,{"title":title,"created_at":datetime.now(timezone.utc).isoformat(timespec="seconds"),"status":status,"payload":payload})
    st.session_state.audit_records=st.session_state.audit_records[:50]

def json_bytes(value: Any) -> bytes:
    return json.dumps(value,indent=2,ensure_ascii=False,default=str).encode()

def download_report(title: str, payload: dict[str,Any], status: str, key: str) -> None:
    a,b=st.columns(2)
    with a: st.download_button("Download JSON",json_bytes(payload),f"{key}.json","application/json",key=f"{key}-json")
    with b:
        safe_title=html.escape(title); safe_payload=html.escape(json.dumps(payload,indent=2,ensure_ascii=False,default=str))
        tone={"PASS":"#285b48","FAIL":"#a4423b","WARNING":"#946a28"}.get(status,"#53635b")
        page=f"<!doctype html><meta charset='utf-8'><title>{safe_title}</title><style>body{{font:15px/1.6 system-ui;background:#f3f5f1;color:#18241e;max-width:900px;margin:48px auto;padding:0 22px}}header,pre{{background:white;border:1px solid #dfe5de;border-radius:10px;padding:24px}}.status{{background:{tone};color:white;padding:4px 8px;border-radius:4px;font:12px monospace}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style><header><small>TRADEGUARD / AUDIT RECORD</small><h1>{safe_title}</h1><span class='status'>{html.escape(status)}</span></header><h2>Details</h2><pre>{safe_payload}</pre><small>Generated locally. This report does not guarantee trading performance.</small>"
        st.download_button("Download HTML",page.encode(),f"{key}.html","text/html",key=f"{key}-html")

def header(section: str,title: str,deck: str) -> None:
    st.markdown(f"<div class='eyebrow'>{html.escape(section)}</div><h1 class='page-title'>{html.escape(title)}</h1><div class='deck'>{html.escape(deck)}</div>",unsafe_allow_html=True)

def badge(value: str) -> None:
    css={"PASS":"pass","FAIL":"fail","WARNING":"warn","POSITIVE ESTIMATE":"positive","NEGATIVE ESTIMATE":"negative"}.get(value,"warn")
    st.markdown(f"<span class='status {css}'>{html.escape(value)}</span>",unsafe_allow_html=True)

def guess(columns: list[str], names: tuple[str,...]) -> str:
    lookup={str(x).lower():x for x in columns}
    return next((lookup[x] for x in names if x in lookup),columns[0])

with st.sidebar:
    st.markdown("<div class='brand'>TradeGuard.<small>Trading systems verification</small></div>",unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    page=st.radio("Workspace",["Overview","Data Integrity","ONNX Inspector","Execution Simulator","Audit Reports"],label_visibility="collapsed")
    st.markdown("<br><hr>",unsafe_allow_html=True)
    st.caption("LOCAL-FIRST · Files are processed on this computer. No TradeGuard upload server is used.")
    st.markdown("<br><hr>",unsafe_allow_html=True)
    st.caption("Support development · Traktir kopi via DANA")
    st.markdown("**085947305271**")
    st.caption("TradeGuard Studio · Alpha")

if page=="Overview":
    header("LOCAL WORKSPACE / 01","Know what you are shipping.","A focused inspection desk for trading data, model deployment and execution assumptions. Choose a workspace from the left. Your files stay on this machine.")
    st.markdown("<div class='section'>Workspaces</div><div class='caption'>No broker connection is required.</div>",unsafe_allow_html=True)
    for code,title,detail in [("01","Data integrity","Check OHLCV quality and point-in-time availability across timeframes."),("02","ONNX inspection","Read graph inputs, outputs, tensor shapes and opset metadata."),("03","Execution costs","Estimate spread, slippage, commission and swap on a round trip."),("04","Audit reports","Review checks from this session and export their results.")]:
        with st.container(border=True): st.markdown(f"**{code} / {title}**  \n<span style='color:#6b766f'>{detail}</span>",unsafe_allow_html=True)
    a,b,c=st.columns(3); a.metric("Checks this session",len(st.session_state.audit_records)); b.metric("Runs locally","Yes","No hosted file upload"); c.metric("Release stage","Alpha","Review assumptions before production")
    st.caption("TradeGuard is a validation toolkit, not a trading strategy or a promise of profitability.")

elif page=="Data Integrity":
    header("DATA / 02","Data integrity","Check candle structure and verify that timeframe features were available when the trading decision was made.")
    tab1,tab2=st.tabs(["OHLCV quality","MTF availability"])
    with tab1:
        st.markdown("<div class='section'>Upload market data</div><div class='caption'>CSV only. The source file is never modified.</div>",unsafe_allow_html=True)
        file=st.file_uploader("Choose an OHLCV CSV",type="csv",key="ohlcv")
        if file:
            try:
                frame=pd.read_csv(file); cols=list(frame.columns)
                if frame.empty or not cols: st.warning("The CSV contains no usable rows or columns.")
                else:
                    st.caption(f"{len(frame):,} rows · {len(cols)} columns · {file.name}")
                    with st.expander("Column mapping",expanded=True):
                        r1,r2,r3=st.columns(3); time_col=r1.selectbox("Timestamp",cols,index=cols.index(guess(cols,("time","timestamp","datetime","date")))); open_col=r2.selectbox("Open",cols,index=cols.index(guess(cols,("open","o")))); high_col=r3.selectbox("High",cols,index=cols.index(guess(cols,("high","h"))))
                        r4,r5,r6=st.columns(3); low_col=r4.selectbox("Low",cols,index=cols.index(guess(cols,("low","l")))); close_col=r5.selectbox("Close",cols,index=cols.index(guess(cols,("close","c")))); vol_opts=["(none)"]+cols; vol_guess=guess(cols,("volume","tick_volume","real_volume")); volume_col=r6.selectbox("Volume",vol_opts,index=vol_opts.index(vol_guess)); interval=st.selectbox("Expected interval",["Do not check","1min","5min","15min","30min","1h","4h","1d"])
                    st.dataframe(frame.head(8),use_container_width=True,hide_index=True)
                    try:
                        chart=frame[[time_col,close_col]].copy(); chart[time_col]=pd.to_datetime(chart[time_col],errors="coerce",utc=True); chart[close_col]=pd.to_numeric(chart[close_col],errors="coerce"); chart=chart.dropna().set_index(time_col)
                        if not chart.empty: st.line_chart(chart,height=180)
                    except Exception: pass
                    if st.button("Run OHLCV audit",type="primary",key="run-ohlcv"):
                        result=validate_ohlcv(frame,timestamp_col=time_col,open_col=open_col,high_col=high_col,low_col=low_col,close_col=close_col,volume_col=None if volume_col=="(none)" else volume_col,expected_interval=None if interval=="Do not check" else interval)
                        payload=result.to_dict(); level="FAIL" if not result.passed else ("WARNING" if result.warnings else "PASS"); st.session_state.ohlcv_result={"file":file.name,"status":level,"payload":payload}; record(f"OHLCV audit — {file.name}",payload,level)
                    result=st.session_state.get("ohlcv_result")
                    if result and result.get("file")==file.name:
                        badge(result["status"]); metrics=result["payload"].get("metrics",{}); a,b,c=st.columns(3); a.metric("Rows",f"{result['payload'].get('rows',0):,}"); b.metric("Invalid OHLC",metrics.get("invalid_ohlc_rows","—")); c.metric("Duplicate times",metrics.get("duplicate_timestamps","—"))
                        for issue in result["payload"].get("errors",[]): st.error(issue)
                        for issue in result["payload"].get("warnings",[]): st.warning(issue)
                        if not result["payload"].get("errors") and not result["payload"].get("warnings"): st.success("No issue was found by the selected checks.")
                        download_report("OHLCV audit",result["payload"],result["status"],"ohlcv-audit")
            except Exception as exc: st.error(f"Could not read or validate this CSV: {exc}")
        else: st.info("Choose a CSV file to begin. Start with a representative sample before auditing a large tick archive.")
    with tab2:
        st.markdown("<div class='section'>Check timeframe availability</div><div class='caption'>Use the time a feature became observable—normally candle close, not candle open.</div>",unsafe_allow_html=True)
        file=st.file_uploader("Choose an aligned MTF CSV",type="csv",key="mtf")
        if file:
            try:
                frame=pd.read_csv(file); cols=list(frame.columns)
                if not cols: st.warning("No columns found.")
                else:
                    decision=st.selectbox("Decision timestamp",cols,index=cols.index(guess(cols,("decision_time","decision_timestamp","time","timestamp")))); candidates=[x for x in cols if x!=decision and any(tag in x.lower() for tag in ("available","close_time","timestamp","_time"))]; sources=st.multiselect("Feature availability columns",[x for x in cols if x!=decision],default=candidates); st.dataframe(frame.head(8),use_container_width=True,hide_index=True)
                    if st.button("Run MTF availability check",type="primary",key="run-mtf"):
                        if not sources: st.warning("Select at least one timeframe availability column.")
                        else:
                            result=validate_mtf_alignment(frame,decision_time_col=decision,source_time_cols=sources); payload=result.to_dict(); level="PASS" if result.passed else "FAIL"; st.session_state.mtf_result={"file":file.name,"status":level,"payload":payload}; record(f"MTF availability — {file.name}",payload,level)
                    result=st.session_state.get("mtf_result")
                    if result and result.get("file")==file.name:
                        badge(result["status"]); a,b=st.columns(2); a.metric("Rows",f"{result['payload'].get('rows',0):,}"); b.metric("Future timestamp violations",result["payload"].get("metrics",{}).get("future_timestamp_violations","—"))
                        for issue in result["payload"].get("errors",[]): st.error(issue)
                        if not result["payload"].get("errors"): st.success("No future-dated source timestamps were found in the selected columns.")
                        download_report("MTF availability audit",result["payload"],result["status"],"mtf-audit")
            except Exception as exc: st.error(f"Could not read this MTF CSV: {exc}")
        else: st.info("Upload an aligned CSV with a decision timestamp and source-availability timestamps for each timeframe.")

elif page=="ONNX Inspector":
    header("MODEL / 03","ONNX inspector","Inspect tensor inputs, outputs, shapes and opset metadata. The graph checker does not certify MT5 parity or trading performance.")
    model=st.file_uploader("Choose an ONNX model",type="onnx",key="onnx-model")
    if model:
        try:
            with tempfile.TemporaryDirectory() as folder:
                model_path = Path(folder) / "uploaded-model.onnx"
                model_path.write_bytes(model.getvalue())
                info = inspect_onnx(str(model_path))
            a,b,c=st.columns(3); a.metric("Graph nodes",info["node_count"]); b.metric("Initializers",info["initializer_count"]); c.metric("Opset imports",len(info["opset_imports"]))
            x,y=st.columns(2)
            with x: st.markdown("**Inputs**"); st.dataframe(pd.DataFrame(info["inputs"]),use_container_width=True,hide_index=True)
            with y: st.markdown("**Outputs**"); st.dataframe(pd.DataFrame(info["outputs"]),use_container_width=True,hide_index=True)
            st.caption("Opset: "+", ".join(f"{op['domain']} {op['version']}" for op in info["opset_imports"]))
            fingerprint=hashlib.sha256(model.getvalue()).hexdigest()
            if st.session_state.get("onnx_fingerprint")!=fingerprint: record(f"ONNX inspection — {model.name}",info,"PASS"); st.session_state.onnx_fingerprint=fingerprint
            st.download_button("Download inspection JSON",json_bytes(info),"onnx-inspection.json","application/json")
            st.markdown("<div class='section'>Optional inference check</div><div class='caption'>Input NPZ keys must match graph input names; arrays must already have the expected dtype, shape and preprocessing.</div>",unsafe_allow_html=True)
            input_file=st.file_uploader("Input tensors (.npz)",type="npz",key="onnx-inputs"); ref_file=st.file_uploader("Reference outputs (.npz, optional)",type="npz",key="onnx-reference")
            if st.button("Run ONNX inference",type="primary",disabled=input_file is None):
                with np.load(io.BytesIO(input_file.getvalue()),allow_pickle=False) as archive: inputs={name:archive[name] for name in archive.files}
                with tempfile.TemporaryDirectory() as folder:
                    model_path = Path(folder) / "uploaded-model.onnx"
                    model_path.write_bytes(model.getvalue())
                    outputs = run_onnx(str(model_path), inputs)
                summary={name:{"shape":list(value.shape),"dtype":str(value.dtype),"finite":bool(np.isfinite(value).all())} for name,value in outputs.items()}; payload={"model":model.name,"inputs":{name:{"shape":list(value.shape),"dtype":str(value.dtype)} for name,value in inputs.items()},"outputs":summary}; level="PASS" if all(x["finite"] for x in summary.values()) else "FAIL"
                if ref_file:
                    with np.load(io.BytesIO(ref_file.getvalue()),allow_pickle=False) as archive: reference={name:archive[name] for name in archive.files}
                    parity=compare_outputs(reference,outputs); payload["parity"]=parity.to_dict(); level="PASS" if parity.passed and level=="PASS" else "FAIL"
                    for issue in parity.errors: st.error(issue)
                record(f"ONNX inference — {model.name}",payload,level); badge(level); st.json(payload); st.download_button("Download inference report",json_bytes(payload),"onnx-inference-report.json","application/json")
        except Exception as exc: st.error(f"ONNX inspection or inference failed: {exc}. Install support with: pip install -e '.[onnx]'")
    else: st.info("Upload an .onnx file to inspect its graph metadata.")

elif page=="Execution Simulator":
    header("EXECUTION / 04","Execution simulator","Estimate a round trip using bid/ask quotes, adverse slippage, commission and signed swap. This is a calculator, not a tick-level broker emulator.")
    with st.form("execution-form"):
        a,b,c=st.columns(3); side=a.selectbox("Position side",["long","short"]); lots=b.number_input("Lots",min_value=.0001,value=.01,step=.01,format="%.4f"); contract=c.number_input("Contract size",min_value=.0001,value=100.0,step=1.0)
        st.markdown("**Entry quote**"); d,e=st.columns(2); entry_bid=d.number_input("Entry bid",min_value=.000001,value=2000.0,format="%.5f"); entry_ask=e.number_input("Entry ask",min_value=.000001,value=2000.2,format="%.5f")
        st.markdown("**Exit quote**"); f,g=st.columns(2); exit_bid=f.number_input("Exit bid",min_value=.000001,value=2001.0,format="%.5f"); exit_ask=g.number_input("Exit ask",min_value=.000001,value=2001.2,format="%.5f")
        st.markdown("**Execution costs**"); h,i,j=st.columns(3); slip=h.number_input("Adverse slippage (price)",min_value=0.0,value=.05,step=.01); commission=i.number_input("Commission / lot / side",min_value=0.0,value=3.5,step=.25); swap=j.number_input("Swap (signed cash)",value=0.0,step=.1,help="Positive adds to PnL; negative reduces it. Total for this round trip.")
        submitted=st.form_submit_button("Calculate round trip",type="primary",use_container_width=True)
    if submitted:
        try:
            result=simulate_round_trip(side,Quote(entry_bid,entry_ask),Quote(exit_bid,exit_ask),lots=lots,config=ExecutionConfig(slippage_price=slip,commission_per_lot_per_side=commission,contract_size=contract,swap=swap)); payload=result.to_dict(); level="POSITIVE ESTIMATE" if result.net_pnl>=0 else "NEGATIVE ESTIMATE"; st.session_state.execution_result={"payload":payload,"status":level}; record(f"Execution estimate — {side.upper()} {lots:g} lot",payload,level)
        except ValueError as exc: st.error(str(exc))
    saved=st.session_state.get("execution_result")
    if saved:
        payload=saved["payload"]; a,b,c=st.columns(3); a.metric("Gross PnL",f"{payload['gross_pnl']:,.2f}"); b.metric("Commission",f"{payload['total_commission']:,.2f}"); c.metric("Net PnL",f"{payload['net_pnl']:,.2f}"); badge(saved["status"])
        st.dataframe(pd.DataFrame([{"Leg":"Entry","Order":payload["entry"]["order_side"].upper(),"Reference":payload["entry"]["reference_price"],"Fill":payload["entry"]["fill_price"],"Commission":payload["entry"]["commission"]},{"Leg":"Exit","Order":payload["exit"]["order_side"].upper(),"Reference":payload["exit"]["reference_price"],"Fill":payload["exit"]["fill_price"],"Commission":payload["exit"]["commission"]}]),use_container_width=True,hide_index=True)
        st.caption("Confirm contract size, commission, swap and account-currency rules against your broker's symbol specification."); download_report("Execution estimate",payload,saved["status"],"execution-estimate")

elif page=="Audit Reports":
    header("REPORTS / 05","Audit records","Review and export checks performed during this browser session. Records are held in memory and cleared when the app restarts.")
    records=st.session_state.audit_records
    if not records: st.info("No audit records yet. Run a check in another workspace first.")
    else:
        a,b,c=st.columns(3); a.metric("Records",len(records)); b.metric("Pass / warning",sum(x["status"] in ("PASS","WARNING") for x in records)); c.metric("Failed",sum(x["status"]=="FAIL" for x in records))
        st.dataframe(pd.DataFrame([{"Check":x["title"],"Created (UTC)":x["created_at"],"Status":x["status"]} for x in records]),use_container_width=True,hide_index=True)
        index=st.selectbox("Choose a record",range(len(records)),format_func=lambda i:f"{records[i]['created_at']} · {records[i]['title']}"); chosen=records[index]; badge(chosen["status"]); st.json(chosen["payload"]); download_report(chosen["title"],chosen["payload"],chosen["status"],f"audit-record-{index}")
        st.download_button("Export all session records",json_bytes(records),"tradeguard-session-audit.json","application/json",use_container_width=True)
