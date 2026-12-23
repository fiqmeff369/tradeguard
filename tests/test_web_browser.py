from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
WEB_ORIGIN = "http://127.0.0.1:5500"
CONNECTOR_URL = "http://127.0.0.1:8765"


def _wait_for(url: str, process: subprocess.Popen, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"Server did not become ready: {url}")


def _onnx_model() -> bytes:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "browser-smoke", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 9)
    return model.SerializeToString()


def _project_zip() -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("demo/README.md", "# Browser audit fixture\n")
        archive.writestr("demo/config.json", json.dumps({"project": "tradeguard-browser-test"}))
    return data.getvalue()


def test_all_five_web_audits_complete_in_real_browser():
    pytest.importorskip("onnx")
    pytest.importorskip("playwright.sync_api")

    connector = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tradeguard.web_connector",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--origins",
            WEB_ORIGIN,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    web = subprocess.Popen(
        [sys.executable, "-m", "http.server", "5500", "--bind", "127.0.0.1", "--directory", str(ROOT / "web")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for(CONNECTOR_URL + "/health", connector)
        _wait_for(WEB_ORIGIN, web)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(WEB_ORIGIN, wait_until="networkidle")
            assert page.locator("#connector-state").inner_text() == "Connection not checked"
            page.locator("#retry-connector").click()
            page.locator("#connector-state").filter(has_text="connected").wait_for(timeout=10000)

            page.locator("#theme-toggle").click()
            assert page.locator("html").get_attribute("data-theme") == "light"
            page.locator("#theme-toggle").click()
            assert page.locator("html").get_attribute("data-theme") == "dark"

            for width in (320, 390, 700):
                page.set_viewport_size({"width": width, "height": 700})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
                    f"Unexpected horizontal overflow at mobile width {width}px"
                )
                assert page.locator("main.main").evaluate("(el) => getComputedStyle(el).marginLeft") == "0px"
                assert page.locator("#mobile-sidebar-toggle").is_visible()
                page.wait_for_function("document.querySelector('#app-sidebar').getBoundingClientRect().right <= 0", timeout=2000)
                assert page.locator("#app-sidebar").evaluate("(el) => el.getBoundingClientRect().right <= 0")
                page.locator("#mobile-sidebar-toggle").click()
                assert page.locator("body").evaluate("(el) => el.classList.contains('sidebar-expanded')")
                sidebar_height = page.locator("#app-sidebar").evaluate("(el) => el.getBoundingClientRect().height")
                assert sidebar_height >= 699, f"Expanded mobile sidebar is only {sidebar_height}px tall"
                header = page.locator("#app-sidebar .sidebar-brand-header")
                assert header.evaluate("(el) => getComputedStyle(el).display") == "flex"
                brand_box = page.locator("#app-sidebar .brand").evaluate("(el) => el.getBoundingClientRect().toJSON()")
                close_box = page.locator("#sidebar-toggle").evaluate("(el) => el.getBoundingClientRect().toJSON()")
                assert brand_box["left"] < close_box["left"] and brand_box["right"] <= close_box["left"], "Brand and close control must occupy separate header columns"
                brand_mark = page.locator("#app-sidebar .brand-mark")
                assert brand_mark.is_visible()
                assert brand_mark.evaluate("(img) => img.complete && img.naturalWidth > 0 && img.getBoundingClientRect().width >= 40"), "Monkey logo must render at a visible size"
                brand_name = page.locator("#app-sidebar .brand>span")
                assert brand_name.is_visible(), "Alpha Fusion wordmark must be visible in the open drawer"
                assert "ALPHA FUSION" in brand_name.inner_text()
                assert page.locator("#sidebar-backdrop").is_visible()
                page.locator("#sidebar-toggle").click()
                assert not page.locator("body").evaluate("(el) => el.classList.contains('sidebar-expanded')")
                assert page.locator("#sidebar-backdrop").is_hidden()
                page.locator("#mobile-sidebar-toggle").click()
                page.keyboard.press("Escape")
                assert not page.locator("body").evaluate("(el) => el.classList.contains('sidebar-expanded')")
            page.set_viewport_size({"width": 768, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 900})
            page.locator("#sidebar-toggle").click()
            page.wait_for_function("document.body.classList.contains('sidebar-collapsed')")
            brand_mark = page.locator("#app-sidebar .brand-mark")
            assert brand_mark.is_visible()
            assert brand_mark.evaluate("(img) => img.complete && img.naturalWidth > 0"), "Original monkey SVG did not load"
            assert page.locator("#app-sidebar .brand>span").is_hidden(), "Brand text must not leak into the collapsed rail"
            page.locator("#sidebar-toggle").click()

            def run(kind: str, name: str, payload: bytes, expected_status: str = "PASS") -> None:
                page.locator(f'.audit-tab[data-kind="{kind}"]').click()
                if kind == "mtf":
                    page.locator("#source-cols").fill("h1_available_at")
                page.locator("#file-input").set_input_files(
                    {"name": name, "mimeType": "application/octet-stream", "buffer": payload}
                )
                page.locator("#run-audit").wait_for(state="attached")
                page.wait_for_function("!document.querySelector('#run-audit').disabled", timeout=10000)
                page.locator("#run-audit").click()
                page.locator("#results:not([hidden])").wait_for(timeout=30000)
                page.locator("#result-status").wait_for()
                status = page.locator("#result-status").inner_text()
                assert status == expected_status, (
                    f"{kind} returned {status}: {page.locator('#result-subtitle').inner_text()} "
                    f"{page.locator('#report-details').inner_text()[:500]}"
                )

            ohlcv = (
                b"time,open,high,low,close,volume\n"
                b"2026-01-01T00:00:00Z,1,2,0.5,1.5,10\n"
                b"2026-01-01T00:01:00Z,1.5,2,1,1.7,11\n"
            )
            run("ohlcv", "ohlcv.csv", ohlcv)
            with page.expect_download() as download_info:
                page.locator("#download-report").click()
            report_download = download_info.value
            assert report_download.suggested_filename == "alpha-fusion-tools-audit-report.json"
            exported_report = json.loads(Path(report_download.path()).read_text(encoding="utf-8"))
            assert exported_report["audit"] == "ohlcv"
            assert len(exported_report["file"]["sha256"]) == 64

            mtf = (
                b"decision_time,h1_available_at\n"
                b"2026-01-01T01:00:00Z,2026-01-01T00:00:00Z\n"
            )
            run("mtf", "mtf.csv", mtf)

            dataset = b"sample_id,value\na,1\nb,2\n"
            run("dataset", "dataset.csv", dataset, "INSPECTED")

            run("onnx", "identity.onnx", _onnx_model(), "INSPECTED")
            onnx_details = page.locator("#report-details").inner_text()
            assert '"node_count": 1' in onnx_details
            assert '"name": "x"' in onnx_details and '"name": "y"' in onnx_details

            run("project", "project.zip", _project_zip(), "REVIEW")
            browser.close()
    finally:
        web.terminate()
        connector.terminate()
        for process in (web, connector):
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
