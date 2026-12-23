const API = "http://127.0.0.1:8765";
const $ = (id) => document.getElementById(id);
let kind = "ohlcv", selectedFile = null, latestReport = null, latestHash = null;
const tabs = [...document.querySelectorAll(".audit-tab")];
const connectorDot = $("connector-dot");

function setConnector(ok, message) {
  connectorDot.className = "pulse " + (ok ? "online" : "offline");
  $("connector-state").textContent = ok ? "Local engine connected" : "Local engine offline";
  $("connector-message").textContent = message;
  updateRunButton();
}
async function checkConnector() {
  try {
    const response = await fetch(API + "/health", {cache:"no-store", signal:AbortSignal.timeout(1800)});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    setConnector(true, "Ready · " + data.capabilities.join(", "));
    return true;
  } catch (_) {
    setConnector(false, "Start the optional connector on your computer to run Python-backed audits.");
    return false;
  }
}
function setKind(next) {
  kind = next;
  tabs.forEach(tab => tab.classList.toggle("selected", tab.dataset.kind === kind));
  $("ohlcv-config").hidden = kind !== "ohlcv";
  $("mtf-config").hidden = kind !== "mtf";
  $("onnx-note").hidden = kind !== "onnx";
  $("file-input").accept = kind === "onnx" ? ".onnx,application/octet-stream" : ".csv,text/csv";
  $("file-hint").textContent = kind === "onnx" ? "ONNX · Maximum 200 MB · Requires local ONNX support" : "CSV · Maximum 50 MB · File stays on your computer";
  $("run-audit").textContent = kind === "onnx" ? "Inspect ONNX →" : "Run audit →";
  if (selectedFile && ((kind === "onnx") !== selectedFile.name.toLowerCase().endsWith(".onnx"))) clearFile();
  updateRunButton();
}
function updateRunButton() {
  $("run-audit").disabled = !selectedFile || connectorDot.classList.contains("offline");
  $("action-hint").textContent = connectorDot.classList.contains("offline")
    ? "Start the local connector to enable Python-backed checks."
    : (selectedFile ? "File is sent only to your local connector after you run the audit." : "Select a file to continue.");
}
function clearFile() {
  selectedFile = null; latestHash = null;
  $("file-input").value = ""; $("file-summary").hidden = true; $("file-summary").textContent = "";
  updateRunButton();
}
async function selectFile(file) {
  if (!file) return;
  const limit = kind === "onnx" ? 200 * 1024 * 1024 : 50 * 1024 * 1024;
  const correct = kind === "onnx" ? file.name.toLowerCase().endsWith(".onnx") : file.name.toLowerCase().endsWith(".csv");
  if (!correct) { alert(kind === "onnx" ? "Choose an .onnx file." : "Choose a .csv file."); return; }
  if (!file.size || file.size > limit) { alert("File size must be between 1 byte and " + Math.round(limit/1024/1024) + " MB."); return; }
  selectedFile = file; latestReport = null;
  $("file-summary").hidden = false;
  $("file-summary").textContent = "Selected: " + file.name + " · " + (file.size/1024/1024).toFixed(2) + " MB · Calculating SHA-256…";
  updateRunButton();
  try {
    const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    latestHash = [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2,"0")).join("");
    $("file-summary").textContent = file.name + " · " + (file.size/1024/1024).toFixed(2) + " MB · SHA-256 " + latestHash.slice(0,20) + "…";
  } catch (_) {
    $("file-summary").textContent = file.name + " · " + (file.size/1024/1024).toFixed(2) + " MB · SHA-256 unavailable in this browser context.";
  }
}
function query(values) {
  const params = new URLSearchParams();
  Object.entries(values).forEach(([k,v]) => params.set(k, v));
  return params.toString();
}
async function runAudit() {
  if (!selectedFile) return;
  const button = $("run-audit"); button.disabled = true; button.textContent = "Auditing…";
  $("results").hidden = true;
  try {
    let endpoint, params = {};
    if (kind === "ohlcv") {
      endpoint = "/v1/audit/ohlcv";
      params = {
        timestamp_col:$("timestamp-col").value.trim(), open_col:$("open-col").value.trim(),
        high_col:$("high-col").value.trim(), low_col:$("low-col").value.trim(),
        close_col:$("close-col").value.trim(), volume_col:$("volume-col").value.trim(),
        expected_interval:$("interval").value.trim()
      };
    } else if (kind === "mtf") {
      endpoint = "/v1/audit/mtf";
      params = {decision_time_col:$("decision-col").value.trim(), source_time_cols:$("source-cols").value.split(",").map(x=>x.trim()).filter(Boolean).join(",")};
    } else {
      endpoint = "/v1/inspect/onnx";
    }
    const response = await fetch(API + endpoint + (Object.keys(params).length ? "?" + query(params) : ""), {
      method:"POST", headers:{"Content-Type":kind === "onnx" ? "application/octet-stream" : "text/csv"},
      body:selectedFile, signal:AbortSignal.timeout(120000)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Local connector returned HTTP " + response.status);
    latestReport = {
      tool:"TradeGuard Web", web_version:"0.1.0", audit:data.audit, status:data.status,
      created_at:new Date().toISOString(), file:{name:selectedFile.name,size_bytes:selectedFile.size,sha256:latestHash},
      processing:"local connector on user's computer", result:data.report
    };
    renderResult(latestReport);
  } catch (error) {
    $("results").hidden = false; $("result-title").textContent = "Audit could not be completed";
    $("result-subtitle").textContent = error.message;
    $("result-status").textContent = "ERROR"; $("result-status").className = "result-status fail";
    $("result-metrics").innerHTML = ""; $("report-details").textContent = "Check that the local connector is running and that the selected file matches the chosen audit.";
  } finally {
    button.textContent = kind === "onnx" ? "Inspect ONNX →" : "Run audit →";
    updateRunButton();
  }
}
function renderResult(report) {
  const result = report.result || {};
  $("results").hidden = false; $("result-title").textContent = report.audit.toUpperCase().replaceAll("-"," ") + " report";
  $("result-subtitle").textContent = report.file.name + " · " + new Date(report.created_at).toLocaleString();
  const status = $("result-status"); status.textContent = report.status; status.className = "result-status" + (report.status === "FAIL" ? " fail" : "");
  const metrics = report.audit === "ohlcv" ? [
    ["Rows", result.rows ?? "—"], ["Duplicate timestamps", result.metrics?.duplicate_timestamps ?? "—"],
    ["Invalid OHLC rows", result.metrics?.invalid_ohlc_rows ?? "—"], ["Out-of-order steps", result.metrics?.out_of_order_timestamps ?? "—"]
  ] : report.audit === "mtf" ? [
    ["Rows", result.rows ?? "—"], ["Future timestamp violations", result.metrics?.future_timestamp_violations ?? "—"]
  ] : [
    ["Graph nodes", result.node_count ?? "—"], ["Initializers", result.initializer_count ?? "—"],
    ["Inputs", result.inputs?.length ?? "—"], ["Outputs", result.outputs?.length ?? "—"]
  ];
  $("result-metrics").innerHTML = metrics.map(([label,value])=>'<div class="metric"><span>'+escapeHtml(label)+'</span><strong>'+escapeHtml(String(value))+'</strong></div>').join("");
  const issues = [...(result.errors || []), ...(result.warnings || [])];
  $("report-details").innerHTML = issues.length ? issues.map(x=>'<div>• '+escapeHtml(x)+'</div>').join("") : "<pre>"+escapeHtml(JSON.stringify(result,null,2))+"</pre>";
  $("results").scrollIntoView({behavior:"smooth",block:"start"});
}
function escapeHtml(value) { return value.replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch])); }
function downloadReport() {
  if (!latestReport) return;
  const blob = new Blob([JSON.stringify(latestReport,null,2)],{type:"application/json"});
  const url = URL.createObjectURL(blob); const a = document.createElement("a");
  a.href=url; a.download="tradeguard-audit-report.json"; a.click(); URL.revokeObjectURL(url);
}
tabs.forEach(tab=>tab.addEventListener("click",()=>setKind(tab.dataset.kind)));
$("file-input").addEventListener("change",event=>selectFile(event.target.files[0]));
$("drop-zone").addEventListener("dragover",event=>{event.preventDefault();$("drop-zone").classList.add("drag");});
$("drop-zone").addEventListener("dragleave",()=>$("drop-zone").classList.remove("drag"));
$("drop-zone").addEventListener("drop",event=>{event.preventDefault();$("drop-zone").classList.remove("drag");selectFile(event.dataTransfer.files[0]);});
$("run-audit").addEventListener("click",runAudit);
$("retry-connector").addEventListener("click",checkConnector);
$("download-report").addEventListener("click",downloadReport);
$("copy-hash").addEventListener("click",async()=>{if(latestHash) await navigator.clipboard.writeText(latestHash);});
checkConnector(); setInterval(checkConnector,10000);
