from __future__ import annotations

import threading
from http.client import HTTPConnection

from http.server import ThreadingHTTPServer

from tradeguard.web_connector import make_handler


def _server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler({"https://fiqmeff369.github.io"}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_health_endpoint_and_cors():
    server = _server()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/health", headers={"Origin": "https://fiqmeff369.github.io"})
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert response.getheader("Access-Control-Allow-Origin") == "https://fiqmeff369.github.io"
        assert b'"ohlcv-csv"' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_disallowed_origin_is_rejected():
    server = _server()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/health", headers={"Origin": "https://evil.example"})
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_ohlcv_csv_audit():
    server = _server()
    try:
        csv = b"time,open,high,low,close,volume\n2026-01-01T00:00:00Z,1,2,0.5,1.5,10\n2026-01-01T00:01:00Z,1.5,2,1,1.7,11\n"
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("POST", "/v1/audit/ohlcv", body=csv, headers={"Content-Type": "text/csv", "Content-Length": str(len(csv))})
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert b'"status": "PASS"' in body
        assert b'"rows": 2' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_mtf_future_timestamp_is_failed():
    server = _server()
    try:
        csv = b"decision_time,h1_available_at\n2026-01-01T00:00:00Z,2026-01-01T01:00:00Z\n"
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("POST", "/v1/audit/mtf?source_time_cols=h1_available_at", body=csv, headers={"Content-Type": "text/csv", "Content-Length": str(len(csv))})
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert b'"status": "FAIL"' in body
        assert b'"future_timestamp_violations": 1' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_unsupported_endpoint_is_rejected():
    server = _server()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("POST", "/v1/execute", body=b"x", headers={"Content-Type": "text/csv", "Content-Length": "1"})
        response = conn.getresponse()
        assert response.status == 404
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_dataset_inspector_supports_jsonl_adapter():
    server = _server()
    try:
        payload = b'{"sample_id":"a","value":1}\n{"sample_id":"b","value":2}\n'
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request(
            "POST",
            "/v1/inspect/dataset?filename=records.jsonl",
            body=payload,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
        )
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert b'"format": "jsonl"' in body
        assert b'"row_count": 2' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_dataset_inspector_reports_supported_adapters():
    server = _server()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/health")
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        for extension in (b".csv", b".jsonl", b".sqlite", b".parquet", b".h5"):
            assert extension in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_project_archive_rejects_path_traversal():
    import io
    import zipfile

    server = _server()
    try:
        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("../outside.txt", "must not escape")
        payload = archive_bytes.getvalue()
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request(
            "POST",
            "/v1/audit/project",
            body=payload,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
        )
        response = conn.getresponse()
        body = response.read()
        assert response.status == 400
        assert b"Unsafe archive path" in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_project_archive_returns_manifest_not_verifiable_when_absent():
    import io
    import zipfile

    server = _server()
    try:
        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr(
                "demo/data.csv",
                "time,open,high,low,close,volume\\n"
                "2026-01-01T00:00:00Z,1,2,0.5,1.5,10\\n"
                "2026-01-01T00:01:00Z,1.5,2,1,1.7,11\\n",
            )
        payload = archive_bytes.getvalue()
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request(
            "POST",
            "/v1/audit/project",
            body=payload,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
        )
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert b'"training_provenance"' in body
        assert b'"NOT_VERIFIABLE"' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_non_loopback_host_header_is_rejected():
    server = _server()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/health", headers={"Host": "attacker.example"})
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_project_audit_verifies_framework_training_manifest(tmp_path):
    import io
    import zipfile

    from tradeguard.integrations import fit_sklearn
    from tradeguard.training import TrainingRun

    class Estimator:
        def fit(self, X, y=None, **kwargs):
            return self

    project = tmp_path / "demo"
    project.mkdir()
    (project / "training.csv").write_text(
        "sample_id,value\na,1\nb,2\n",
        encoding="utf-8",
    )
    with TrainingRun(project, framework="scikit-learn") as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        fit_sklearn(
            run,
            Estimator(),
            [[1.0], [2.0]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
        )

    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        for path in project.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(tmp_path))

    server = _server()
    try:
        payload = archive_bytes.getvalue()
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request(
            "POST",
            "/v1/audit/project",
            body=payload,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
        )
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        # The fixture intentionally has no Git revision or exported model artifact,
        # so the provenance result should be WARNING rather than an overstated PASS.
        assert b'"training_provenance": {"status": "WARNING"' in body
        assert b'"fit_0_membership": "PASS"' in body
        assert b'"frameworks_recorded_in_manifest": ["scikit-learn"]' in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
