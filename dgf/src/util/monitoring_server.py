# Copyright 2022 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight localhost HTTP server for live training metric plots."""

from __future__ import annotations

from collections.abc import Mapping
import http.server
import json
import math
import threading
import time
from typing import Any

from dgf.src.util import log

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DGF Training Monitor</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 20px; color: #202124; background: #fff; }
  header { display: flex; align-items: baseline; gap: 16px; margin-bottom: 16px; border-bottom: 1px solid #dadce0; padding-bottom: 10px; }
  h1 { font-size: 18px; margin: 0; }
  .meta { font-size: 13px; color: #5f6368; }
  .badge { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 10px; }
  .running { background: #e6f4ea; color: #137333; }
  .stopped { background: #f1f3f4; color: #5f6368; }
  table { border-collapse: collapse; margin-bottom: 20px; font-size: 13px; }
  th, td { text-align: left; padding: 4px 12px; border-bottom: 1px solid #e8eaed; }
  th { color: #5f6368; font-weight: 600; }
  td.num { font-variant-numeric: tabular-nums; text-align: right; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }
  .card { border: 1px solid #dadce0; border-radius: 6px; padding: 10px 12px; }
  .card-title { display: flex; justify-content: space-between; align-items: baseline; font-size: 14px; font-weight: 600; margin-bottom: 6px; }
  .legend { font-size: 12px; font-weight: 400; display: flex; gap: 10px; }
  .legend span { display: inline-flex; align-items: center; gap: 4px; }
  .swatch { width: 10px; height: 3px; display: inline-block; }
  svg { width: 100%; height: 210px; display: block; }
  .axis { stroke: #dadce0; stroke-width: 1; }
  .gridline { stroke: #f1f3f4; stroke-width: 1; }
  .tick { fill: #5f6368; font-size: 11px; }
</style>
</head>
<body>
<header>
  <h1>DGF Training Monitor</h1>
  <span id="status" class="badge running">Running</span>
  <span id="meta" class="meta">Waiting for metrics...</span>
</header>
<div id="summary"></div>
<div id="charts" class="grid"></div>
<script>
const COLORS = { train: '#1a73e8', valid: '#e37400', other: '#188038' };

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function fmt(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000 || a < 1e-3) return v.toExponential(3);
  return v.toPrecision(4);
}

function fmtDuration(s) {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

function groupSeries(series) {
  const groups = {};
  for (const [key, points] of Object.entries(series)) {
    let split = 'other', name = key;
    if (key.startsWith('train-')) { split = 'train'; name = key.slice(6); }
    else if (key.startsWith('valid-')) { split = 'valid'; name = key.slice(6); }
    if (!groups[name]) groups[name] = {};
    groups[name][split] = points;
  }
  return groups;
}

function renderSummary(groups) {
  const names = Object.keys(groups).sort();
  if (!names.length) { document.getElementById('summary').innerHTML = ''; return; }
  let html = '<table><thead><tr><th>Metric</th><th>Train</th><th>Valid</th></tr></thead><tbody>';
  for (const name of names) {
    const g = groups[name];
    const last = (pts) => (pts && pts.length) ? pts[pts.length - 1][1] : null;
    const t = last(g.train ?? g.other);
    const v = last(g.valid);
    html += `<tr><td>${esc(name)}</td><td class="num">${fmt(t)}</td><td class="num">${fmt(v)}</td></tr>`;
  }
  html += '</tbody></table>';
  document.getElementById('summary').innerHTML = html;
}

function renderPlot(name, splits) {
  const W = 440, H = 210, ML = 56, MR = 14, MT = 10, MB = 26;
  const PW = W - ML - MR, PH = H - MT - MB;
  const allPts = Object.values(splits).flat();
  if (!allPts.length) return '';

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of allPts) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { const d = Math.abs(minY) * 0.1 || 1; minY -= d; maxY += d; }
  const padY = (maxY - minY) * 0.05;
  minY -= padY; maxY += padY;

  const sx = (x) => ML + ((x - minX) / (maxX - minX)) * PW;
  const sy = (y) => MT + PH - ((y - minY) / (maxY - minY)) * PH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    svg += `<line class="gridline" x1="${ML}" y1="${yp}" x2="${W - MR}" y2="${yp}"/>`;
    svg += `<text class="tick" x="${ML - 6}" y="${yp + 4}" text-anchor="end">${fmt(yv)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xv = minX + (i / 4) * (maxX - minX);
    const xp = sx(xv);
    svg += `<text class="tick" x="${xp}" y="${H - 6}" text-anchor="middle">${Math.round(xv)}</text>`;
  }
  svg += `<line class="axis" x1="${ML}" y1="${MT}" x2="${ML}" y2="${MT + PH}"/>`;
  svg += `<line class="axis" x1="${ML}" y1="${MT + PH}" x2="${W - MR}" y2="${MT + PH}"/>`;

  let legend = '';
  for (const split of ['train', 'valid', 'other']) {
    const pts = splits[split];
    if (!pts || !pts.length) continue;
    const color = COLORS[split];
    const label = split === 'other' ? name : split;
    legend += `<span><i class="swatch" style="background:${color}"></i>${esc(label)}</span>`;
    if (pts.length > 1) {
      const d = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.8"/>`;
    }
    const last = pts[pts.length - 1];
    svg += `<circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="3" fill="${color}"><title>step ${last[0]}: ${fmt(last[1])}</title></circle>`;
  }
  svg += '</svg>';
  return `<div class="card"><div class="card-title"><span>${esc(name)}</span><span class="legend">${legend}</span></div>${svg}</div>`;
}

async function poll() {
  try {
    const resp = await fetch('/metrics.json', { cache: 'no-store' });
    if (!resp.ok) throw new Error(resp.statusText);
    const data = await resp.json();
    const badge = document.getElementById('status');
    badge.textContent = data.status || 'Running';
    badge.className = 'badge running';
    const metaParts = [data.latest_step !== null ? `Step ${data.latest_step}` : 'Waiting for metrics'];
    if (data.steps_per_sec !== null && data.steps_per_sec !== undefined) {
      metaParts.push(`${fmt(data.steps_per_sec)} steps/s`);
    }
    metaParts.push(`elapsed ${fmtDuration(data.elapsed_seconds)}`);
    document.getElementById('meta').textContent = metaParts.join(', ');
    const groups = groupSeries(data.series || {});
    renderSummary(groups);
    const names = Object.keys(groups).sort();
    document.getElementById('charts').innerHTML = names.map((n) => renderPlot(n, groups[n])).join('');
    setTimeout(poll, 2000);
  } catch (_) {
    const badge = document.getElementById('status');
    badge.textContent = 'Stopped';
    badge.className = 'badge stopped';
  }
}
poll();
</script>
</body>
</html>
"""


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
  """ThreadingHTTPServer that allows fast port reuse and daemon threads."""

  allow_reuse_address = True
  daemon_threads = True


class MonitoringServer:
  """Localhost HTTP server displaying live training and validation metrics.

  Implements the MetricWriter protocol (write_scalars, flush, close) so it can
  be attached directly to flax_train.train.

  Usage example:

  ```python
  with MonitoringServer(port=8080) as server:
    server.write_scalars(100, {"train-loss": 0.42, "valid-loss": 0.51})
  ```
  """

  def __init__(self, port: int):
    """Starts the monitoring HTTP server on 127.0.0.1:<port>.

    Args:
      port: TCP port to bind on localhost. Pass 0 to pick a free ephemeral port.
    """
    self._lock = threading.Lock()
    self._series: dict[str, list[tuple[int, float]]] = {}
    self._latest_step: int | None = None
    self._last_step_time: float | None = None
    self._steps_per_sec: float | None = None
    self._status = "Starting"
    self._start_time = time.monotonic()
    self._closed = False

    server_ref = self

    class _Handler(http.server.BaseHTTPRequestHandler):

      def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
          body = _INDEX_HTML.encode("utf-8")
          self.send_response(200)
          self.send_header("Content-Type", "text/html; charset=utf-8")
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)
        elif self.path == "/metrics.json":
          body = json.dumps(server_ref._snapshot()).encode("utf-8")
          self.send_response(200)
          self.send_header("Content-Type", "application/json")
          self.send_header("Cache-Control", "no-store")
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)
        else:
          self.send_error(404)

      def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
        del format, args

    self._httpd = _QuietThreadingHTTPServer(("127.0.0.1", port), _Handler)
    self._port = int(self._httpd.server_address[1])
    self._thread = threading.Thread(
        target=self._httpd.serve_forever,
        name="dgf-monitoring-server",
        daemon=True,
    )
    self._thread.start()
    log.info("Monitoring server running at http://127.0.0.1:%d/", self._port)

  @property
  def port(self) -> int:
    """Gets the bound TCP port."""
    return self._port

  def _snapshot(self) -> dict[str, Any]:
    with self._lock:
      return {
          "status": self._status,
          "latest_step": self._latest_step,
          "steps_per_sec": self._steps_per_sec,
          "elapsed_seconds": time.monotonic() - self._start_time,
          "series": {k: list(v) for k, v in self._series.items()},
      }

  def set_status(self, status: str) -> None:
    """Sets the current training phase shown in the monitor header."""
    with self._lock:
      self._status = status

  def write_scalars(self, step: int, scalars: Mapping[str, Any]) -> None:
    """Records scalar metrics for a training or validation step."""
    step_int = int(step)
    now = time.monotonic()
    with self._lock:
      if self._latest_step is None or step_int > self._latest_step:
        if (
            self._latest_step is not None
            and self._last_step_time is not None
            and now > self._last_step_time
        ):
          self._steps_per_sec = (step_int - self._latest_step) / (
              now - self._last_step_time
          )
        self._latest_step = step_int
        self._last_step_time = now
      for name, raw_value in scalars.items():
        try:
          value = float(raw_value)
        except (TypeError, ValueError):
          continue
        if not math.isfinite(value):
          continue
        self._series.setdefault(name, []).append((step_int, value))

  def flush(self) -> None:
    """No-op for MetricWriter compatibility."""

  def close(self) -> None:
    """Stops the HTTP server and releases its socket."""
    with self._lock:
      if self._closed:
        return
      self._closed = True
    self._httpd.shutdown()
    self._httpd.server_close()
    self._thread.join(timeout=5.0)

  def __enter__(self) -> MonitoringServer:
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()
