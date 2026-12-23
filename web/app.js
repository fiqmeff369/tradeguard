const API="http://127.0.0.1:8765", $=id=>document.getElementById(id);
let kind="ohlcv",selectedFile=null,latestReport=null,latestHash=null;
const tabs=[...document.querySelectorAll(".audit-tab")],dot=$("connector-dot");
function setConnector(ok,msg){dot.className="pulse "+(ok?"online":"offline");$("connector-state").textContent=ok?"Local engine connected":"Local engine offline";$("connector-message").textContent=msg;updateRunButton()}
async function checkConnector(){try{const r=await fetch(API+"/health",{mode:"cors",targetAddressSpace:"loopback",cache:"no-store",signal:AbortSignal.timeout(2500)});if(!r.ok)throw Error("HTTP "+r.status);const d=await r.json();setConnector(true,"Ready · "+d.dataset_extensions.join(", "));return true}catch(_){setConnector(false,"Connection unavailable. Confirm the connector is running and allow loopback access for this site in browser permissions, then retry.");return false}}
function accepted(){return kind==="project"?[".zip"]:kind==="onnx"?[".onnx"]:kind==="dataset"?[".csv",".jsonl",".ndjson",".sqlite",".sqlite3",".db",".parquet",".pq",".feather",".arrow",".ipc",".h5",".hdf5"]:[".csv"]}
function setKind(next){kind=next;latestReport=null;$("results").hidden=true;tabs.forEach(t=>t.classList.toggle("selected",t.dataset.kind===kind));$("ohlcv-config").hidden=kind!=="ohlcv";$("mtf-config").hidden=kind!=="mtf";$("dataset-config").hidden=kind!=="dataset";$("onnx-note").hidden=kind!=="onnx";$("project-note").hidden=kind!=="project";$("file-input").accept=accepted().join(",");$("file-hint").textContent=kind==="project"?"ZIP project archive · Maximum 500 MB · Processed locally":kind==="onnx"?"ONNX · Maximum 200 MB · Requires local ONNX support":kind==="dataset"?"CSV · JSONL · SQLite · Parquet · Feather · Arrow · HDF5 · Maximum 250 MB":"CSV · Maximum 50 MB · File stays on your computer";$("run-audit").textContent=kind==="onnx"?"Inspect ONNX →":kind==="dataset"?"Inspect dataset →":kind==="project"?"Audit project →":"Run audit →";if(selectedFile&&!accepted().some(s=>selectedFile.name.toLowerCase().endsWith(s)))clearFile();updateRunButton()}
function updateRunButton(){$("run-audit").disabled=!selectedFile||dot.classList.contains("offline");$("action-hint").textContent=dot.classList.contains("offline")?"Start the local connector to enable Python-backed checks.":selectedFile?"Selected file is sent only to your local connector after you run the audit.":"Select a file to continue."}
function clearFile(){selectedFile=null;latestHash=null;$("file-input").value="";$("file-summary").hidden=true;updateRunButton()}
async function selectFile(file){if(!file)return;const extOk=accepted().some(s=>file.name.toLowerCase().endsWith(s));const max=kind==="project"?500:kind==="onnx"?200:kind==="dataset"?250:50;if(!extOk){alert("This audit does not support that file extension.");return}if(!file.size||file.size>max*1024*1024){alert("File size must be between 1 byte and "+max+" MB.");return}selectedFile=file;latestReport=null;latestHash=null;$("file-summary").hidden=false;$("file-summary").textContent=file.name+" · "+(file.size/1048576).toFixed(2)+" MB · Calculating SHA-256…";updateRunButton();if(file.size<=64*1024*1024){try{const digest=await crypto.subtle.digest("SHA-256",await file.arrayBuffer());latestHash=[...new Uint8Array(digest)].map(x=>x.toString(16).padStart(2,"0")).join("");$("file-summary").textContent=file.name+" · "+(file.size/1048576).toFixed(2)+" MB · SHA-256 "+latestHash.slice(0,20)+"…"}catch(_){$("file-summary").textContent=file.name+" · "+(file.size/1048576).toFixed(2)+" MB · SHA-256 unavailable"}}else{$("file-summary").textContent=file.name+" · "+(file.size/1048576).toFixed(2)+" MB · SHA-256 skipped for large file to limit browser memory use"}}
function query(obj){const p=new URLSearchParams();Object.entries(obj).forEach(([k,v])=>p.set(k,v));return p.toString()}
async function runAudit(){if(!selectedFile)return;const b=$("run-audit");b.disabled=true;b.textContent="Auditing…";$("results").hidden=true;try{let endpoint,params={},type="text/csv";if(kind==="ohlcv"){endpoint="/v1/audit/ohlcv";params={timestamp_col:$("timestamp-col").value.trim(),open_col:$("open-col").value.trim(),high_col:$("high-col").value.trim(),low_col:$("low-col").value.trim(),close_col:$("close-col").value.trim(),volume_col:$("volume-col").value.trim(),expected_interval:$("interval").value.trim()}}else if(kind==="mtf"){endpoint="/v1/audit/mtf";params={decision_time_col:$("decision-col").value.trim(),source_time_cols:$("source-cols").value.trim()}}else if(kind==="dataset"){endpoint="/v1/inspect/dataset";type="application/octet-stream";params={filename:selectedFile.name,table:$("dataset-table").value.trim(),group:$("dataset-group").value.trim(),batch_size:$("dataset-batch").value}}else if(kind==="onnx"){endpoint="/v1/inspect/onnx";type="application/octet-stream"}else{endpoint="/v1/audit/project";type="application/octet-stream"}const r=await fetch(API+endpoint+(Object.keys(params).length?"?"+query(params):""),{method:"POST",mode:"cors",targetAddressSpace:"loopback",headers:{"Content-Type":type},body:selectedFile,signal:AbortSignal.timeout(180000)});const data=await r.json();if(!r.ok)throw Error(data.error||"Connector returned HTTP "+r.status);latestReport={tool:"Alpha Fusion Tools Web",web_version:"0.2.0",audit:data.audit,status:data.status,created_at:new Date().toISOString(),file:{name:selectedFile.name,size_bytes:selectedFile.size,sha256:latestHash},processing:"local connector on user's computer",result:data.report};renderResult(latestReport)}catch(e){$("results").hidden=false;$("result-title").textContent="Audit could not be completed";$("result-subtitle").textContent=e.message;$("result-status").textContent="ERROR";$("result-status").className="result-status fail";$("result-metrics").innerHTML="";$("report-details").textContent="Check connector status, optional dependencies and selected file format."}finally{b.textContent=kind==="onnx"?"Inspect ONNX →":kind==="dataset"?"Inspect dataset →":kind==="project"?"Audit project →":"Run audit →";updateRunButton()}}
function esc(v){return String(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function renderResult(r){$("results").hidden=false;$("result-title").textContent=r.audit.toUpperCase().replaceAll("-"," ")+" report";$("result-subtitle").textContent=r.file.name+" · "+new Date(r.created_at).toLocaleString();const st=$("result-status");st.textContent=r.status;st.className="result-status"+(["FAIL","ERROR"].includes(r.status)?" fail":"");const x=r.result||{};let metrics=[];if(r.audit==="ohlcv")metrics=[["Rows",x.rows??"—"],["Duplicate timestamps",x.metrics?.duplicate_timestamps??"—"],["Invalid OHLC rows",x.metrics?.invalid_ohlc_rows??"—"],["Out-of-order steps",x.metrics?.out_of_order_timestamps??"—"]];else if(r.audit==="mtf")metrics=[["Rows",x.rows??"—"],["Future timestamp violations",x.metrics?.future_timestamp_violations??"—"]];else if(r.audit==="dataset-inspection")metrics=[["Format",x.format],["Rows",x.row_count],["Columns",x.columns?.length??"—"]];else if(r.audit==="onnx-inspection")metrics=[["Graph nodes",x.node_count??"—"],["Initializers",x.initializer_count??"—"],["Inputs",x.inputs?.length??"—"],["Outputs",x.outputs?.length??"—"]];else{const p=x.project_audit||{},m=x.training_provenance||{};metrics=[["Project audit",p.overall_status??"—"],["Files found",p.discovery?.files_found??"—"],["Training manifest",m.status??"—"],["Training checks",Object.keys(m.checks||{}).length]]} $("result-metrics").innerHTML=metrics.map(([a,b])=>'<div class="metric"><span>'+esc(a)+'</span><strong>'+esc(b??"—")+'</strong></div>').join("");$("report-details").innerHTML="<pre>"+esc(JSON.stringify(x,null,2))+"</pre>";$("results").scrollIntoView({behavior:"smooth",block:"start"})}
function downloadReport(){if(!latestReport)return;const u=URL.createObjectURL(new Blob([JSON.stringify(latestReport,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="alpha-fusion-tools-audit-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
tabs.forEach(t=>t.addEventListener("click",()=>setKind(t.dataset.kind)));$("file-input").addEventListener("change",e=>selectFile(e.target.files[0]));$("drop-zone").addEventListener("dragover",e=>{e.preventDefault();$("drop-zone").classList.add("drag")});$("drop-zone").addEventListener("dragleave",()=>$("drop-zone").classList.remove("drag"));$("drop-zone").addEventListener("drop",e=>{e.preventDefault();$("drop-zone").classList.remove("drag");selectFile(e.dataTransfer.files[0])});$("run-audit").addEventListener("click",runAudit);$("retry-connector").addEventListener("click",checkConnector);$("download-report").addEventListener("click",downloadReport);$("copy-hash").addEventListener("click",async()=>{if(latestHash)await navigator.clipboard.writeText(latestHash)});// Do not probe localhost automatically: modern browsers require a user gesture and may ask for loopback permission.

document.querySelectorAll("[data-open-audit]").forEach(item=>item.addEventListener("click",()=>{setKind(item.dataset.openAudit);document.querySelectorAll(".nav-action").forEach(n=>n.classList.toggle("active",n===item));$("audit").scrollIntoView({behavior:"smooth",block:"start"})}));


// Sidebar collapse/expand and persistent light/dark theme.
(()=>{
 const root=document.documentElement,body=document.body,sidebar=document.getElementById("app-sidebar");
 const toggle=document.getElementById("sidebar-toggle"),themeButton=document.getElementById("theme-toggle");
 const mobileToggle=document.getElementById("mobile-sidebar-toggle");
 const backdrop=document.getElementById("sidebar-backdrop");
 const themeLabel=document.getElementById("theme-label"),themeIcon=document.getElementById("theme-icon");
 const mobile=()=>window.matchMedia("(max-width:700px)").matches;
 function setSidebar(expanded){
   body.classList.toggle("sidebar-expanded",expanded&&mobile());
   body.classList.toggle("sidebar-collapsed",!expanded&&!mobile());
   toggle.setAttribute("aria-expanded",String(expanded));
   if(mobileToggle){mobileToggle.setAttribute("aria-expanded",String(expanded&&mobile()));mobileToggle.setAttribute("aria-label",expanded&&mobile()?"Close navigation":"Open navigation");mobileToggle.querySelector("span").textContent=expanded&&mobile()?"×":"☰";}
   toggle.setAttribute("aria-label",expanded?"Collapse sidebar":"Expand sidebar");
   toggle.title=expanded?"Collapse sidebar":"Expand sidebar";
   toggle.querySelector("span").textContent=expanded?"×":"☰";
   if(backdrop)backdrop.hidden=!(expanded&&mobile());
 }
 setSidebar(!mobile());
 toggle.addEventListener("click",()=>setSidebar(mobile()?!body.classList.contains("sidebar-expanded"):body.classList.contains("sidebar-collapsed")));
 if(mobileToggle)mobileToggle.addEventListener("click",()=>setSidebar(!body.classList.contains("sidebar-expanded")));
 if(backdrop)backdrop.addEventListener("click",()=>setSidebar(false));
 document.addEventListener("keydown",event=>{if(event.key==="Escape"&&body.classList.contains("sidebar-expanded")){setSidebar(false);toggle.focus()}});
 window.addEventListener("resize",()=>setSidebar(!mobile()));
 document.querySelectorAll(".sidebar .nav-item").forEach(item=>{
   const label=item.textContent.trim().replace(/\s+/g," ");
   if(label)item.title=label;
   item.addEventListener("click",()=>{if(mobile())setSidebar(false)});
 });
 function setTheme(theme){
   root.dataset.theme=theme;
   const light=theme==="light";
   themeLabel.textContent=light?"Dark mode":"Light mode";
   themeIcon.textContent=light?"☾":"☼";
   themeButton.setAttribute("aria-label",light?"Switch to dark mode":"Switch to light mode");
   try{localStorage.setItem("alpha-fusion-theme",theme)}catch(_){}
 }
 let saved="dark";try{saved=localStorage.getItem("alpha-fusion-theme")||"dark"}catch(_){}
 setTheme(saved);
 themeButton.addEventListener("click",()=>setTheme(root.dataset.theme==="light"?"dark":"light"));
})();
