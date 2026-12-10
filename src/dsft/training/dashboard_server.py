r"""
Global context:
Lightweight real-time training and evaluation monitoring dashboard built with
FastAPI + Uvicorn (https://fastapi.tiangolo.com/) and Plotly.js.
Reads live JSONL streams from `logs/telemetry/*.jsonl` and completed result JSONs
from `results/*.json`, auto-refreshing every 3 seconds so the user can monitor
diffusion NELBO, SFT loss, live running test accuracy, peak VRAM, and experiment
comparisons in real time during long training runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from dsft.config import get_config
from dsft.logging_utils import load_jsonl


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>D-SFT Live Training & Accuracy Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body { font-family: Inter, system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
    header { padding: 18px 28px; background: linear-gradient(90deg, #1e293b, #0f766e); display: flex; justify-content: space-between; align-items: center; }
    h1 { margin: 0; font-size: 1.3rem; }
    .badge { background: #14b8a6; color: #042f2e; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 0.8rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; padding: 20px 28px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }
    th { color: #5eead4; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Diffusion-Corrected Supervised Finetuning (D-SFT) — Live Monitor</h1>
      <small>Auto-refreshes every 3s from <code>logs/telemetry/*.jsonl</code> &amp; <code>results/*.json</code></small>
    </div>
    <span class="badge" id="status-badge">LIVE</span>
  </header>
  <div class="grid">
    <div class="card"><div id="loss-chart" style="height:340px;"></div></div>
    <div class="card"><div id="acc-chart" style="height:340px;"></div></div>
    <div class="card"><div id="vram-chart" style="height:300px;"></div></div>
    <div class="card">
      <h3 style="margin-top:0;color:#5eead4;">Completed Evaluation Summaries</h3>
      <table id="eval-table"><thead><tr><th>Run</th><th>Domain</th><th>Accuracy</th><th>KL/tok</th></tr></thead><tbody></tbody></table>
    </div>
  </div>
  <script>
    async function refresh() {
      const resp = await fetch('/api/state');
      const data = await resp.json();
      const layoutBase = { paper_bgcolor: '#1e293b', plot_bgcolor: '#0f172a', font: { color: '#e2e8f0' }, margin: { t: 40, r: 20, b: 40, l: 55 } };

      const lossTraces = [];
      const accTraces = [];
      const vramTraces = [];
      for (const [run, rows] of Object.entries(data.telemetry)) {
        const lossPts = rows.filter(r => r.loss !== undefined || r.eval_loss !== undefined);
        if (lossPts.length) {
          lossTraces.push({ x: lossPts.map(r => r.step ?? 0), y: lossPts.map(r => r.loss ?? r.eval_loss), mode: 'lines+markers', name: run });
        }
        const accPts = rows.filter(r => r.running_accuracy !== undefined);
        if (accPts.length) {
          accTraces.push({ x: accPts.map(r => r.done ?? 0), y: accPts.map(r => r.running_accuracy * 100), mode: 'lines+markers', name: run });
        }
        const vramPts = rows.filter(r => r.vram_gb !== undefined);
        if (vramPts.length) {
          vramTraces.push({ x: vramPts.map((r, i) => r.step ?? i), y: vramPts.map(r => r.vram_gb), mode: 'lines', name: run });
        }
      }
      Plotly.newPlot('loss-chart', lossTraces, { ...layoutBase, title: 'Live Training & Diffusion Loss', xaxis: { title: 'Step' }, yaxis: { title: 'Loss' } });
      Plotly.newPlot('acc-chart', accTraces, { ...layoutBase, title: 'Real-Time Running Eval Accuracy (%)', xaxis: { title: 'Evaluated Items' }, yaxis: { title: 'Accuracy (%)', range: [0, 100] } });
      Plotly.newPlot('vram-chart', vramTraces, { ...layoutBase, title: 'Peak GPU VRAM (GB / 8 GB RTX 5070)', xaxis: { title: 'Step' }, yaxis: { title: 'VRAM (GB)', range: [0, 8.5] } });

      const tbody = document.querySelector('#eval-table tbody');
      tbody.innerHTML = '';
      for (const ev of data.results) {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${ev.run_name}</td><td>${ev.domain ?? '-'}</td><td>${ev.accuracy !== undefined ? (ev.accuracy * 100).toFixed(2) + '%' : '-'}</td><td>${ev.empirical_reverse_kl_per_token ?? '-'}</td>`;
        tbody.appendChild(tr);
      }
      document.getElementById('status-badge').textContent = 'UPDATED ' + new Date().toLocaleTimeString();
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""


def create_dashboard_app(telemetry_dir: Path | None = None, results_dir: Path | None = None) -> FastAPI:
    """Build the FastAPI live dashboard serving HTML UI and `/api/state` JSON snapshots."""
    cfg = get_config()
    t_dir = telemetry_dir or cfg.paths.telemetry_dir
    r_dir = results_dir or cfg.paths.results_dir

    app = FastAPI(title="D-SFT Live Training & Accuracy Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    @app.get("/api/state", response_class=JSONResponse)
    def api_state() -> dict[str, Any]:
        # Local explanation: Read all active JSONL telemetry files and completed JSON summaries.
        telemetry: dict[str, list[dict[str, Any]]] = {}
        if t_dir.exists():
            for fp in sorted(t_dir.glob("*.jsonl")):
                telemetry[fp.stem] = load_jsonl(fp)[-500:]
        results: list[dict[str, Any]] = []
        if r_dir.exists():
            for fp in sorted(r_dir.glob("*.json")):
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and "run_name" in data:
                        results.append(data)
                except Exception:
                    continue
        return {"telemetry": telemetry, "results": results}

    return app


def main() -> None:
    """Launch the live monitoring dashboard via Uvicorn."""
    import uvicorn

    cfg = get_config()
    app = create_dashboard_app(cfg.paths.telemetry_dir, cfg.paths.results_dir)
    uvicorn.run(app, host="127.0.0.1", port=cfg.dashboard_port)


if __name__ == "__main__":
    main()
