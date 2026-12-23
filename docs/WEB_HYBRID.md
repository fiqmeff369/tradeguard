# TradeGuard Web (Hybrid)

TradeGuard Web is a static browser interface hosted on GitHub Pages, paired with an
optional Python connector that runs on the user's own computer. GitHub Pages serves
only HTML, CSS and JavaScript; it does not execute the Python audit engine.

## Architecture and privacy

- The static website is hosted from the repository's `web/` directory.
- SHA-256 file fingerprinting is performed in the browser using Web Crypto.
- When the user explicitly starts an audit, the selected file is sent to
  `http://127.0.0.1:8765`, the loopback-only connector on that same computer.
- The connector exposes a small allowlisted API for CSV OHLCV checks, MTF
  availability checks and ONNX graph inspection.
- Uploaded Python source and notebooks are never executed.
- No dataset, model or audit file is uploaded to a TradeGuard cloud service.

The current web preview exposes CSV OHLCV and MTF checks plus ONNX inspection.
The full Python toolkit retains its broader format and framework integrations;
those are not all surfaced in this first web milestone.

## Run the local connector

From the repository root:

```bash
python -m pip install -e .
tradeguard-web-connector
```

Keep the terminal open while using the website. By default the connector listens
only on `127.0.0.1:8765`. Do not bind it to a public network interface.

For local frontend development, serve the `web/` directory from a local HTTP
server, for example:

```bash
python -m http.server 5500 --directory web
```

Then open `http://127.0.0.1:5500`. This development origin is allowed by default.
For a different trusted website origin, set `TRADEGUARD_WEB_ORIGINS` to a
comma-separated allowlist before starting the connector.

## Supported web endpoints

- `GET /health` — connector status and capabilities.
- `POST /v1/audit/ohlcv` — raw CSV body, `Content-Type: text/csv`.
- `POST /v1/audit/mtf` — raw CSV body, `Content-Type: text/csv`.
- `POST /v1/inspect/onnx` — ONNX bytes, `Content-Type: application/octet-stream`;
  requires `pip install -e ".[onnx]"`.

The connector enforces upload-size limits, checks browser origins, binds to loopback,
and does not log request bodies. The browser UI currently targets
`https://fiqmeff369.github.io`; if the repository uses a custom Pages domain,
add that exact origin to `TRADEGUARD_WEB_ORIGINS`.

## GitHub Pages deployment

The workflow in `.github/workflows/pages.yml` deploys the static `web/` directory
when changes reach `main`. In repository settings, set **Pages → Build and
deployment → Source** to **GitHub Actions**. The first deployment may require
enabling Pages for the repository. The workflow must run on `main`; feature-branch
previews do not publish the production site.

## Current limitations

- The connector is a local companion process; it is not a hosted backend.
- Browser-side checks are currently limited to file metadata and SHA-256.
- Framework training provenance, Python project scans and additional dataset
  formats remain available through the Python toolkit and are planned for later
  web/connector integration.
- A clean report means only that the selected checks passed with the supplied
  evidence. It is not proof of no leakage, model correctness, or profitability.
