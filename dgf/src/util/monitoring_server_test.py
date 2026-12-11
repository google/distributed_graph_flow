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

"""Tests for monitoring_server."""

import json
import urllib.error
import urllib.request

from absl.testing import absltest
from dgf.src.util import monitoring_server


class MonitoringServerTest(absltest.TestCase):

  def _get(self, port: int, path: str) -> tuple[int, str, bytes]:
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=5) as resp:
      return resp.status, resp.headers.get("Content-Type", ""), resp.read()

  def test_serves_html_and_live_metrics(self):
    with monitoring_server.MonitoringServer(port=0) as server:
      self.assertGreater(server.port, 0)

      status, content_type, body = self._get(server.port, "/")
      self.assertEqual(status, 200)
      self.assertIn("text/html", content_type)
      self.assertIn(b"/metrics.json", body)
      # Metric names are escaped before they are inserted in the page.
      self.assertIn(b"${esc(name)}", body)
      self.assertNotIn(b"${name}", body)

      server.set_status("Training")
      server.write_scalars(10, {"train-loss": 0.8, "ignored": "text"})
      server.write_scalars(10, {"valid-loss": 0.9, "nan-metric": float("nan")})
      server.write_scalars(20, {"train-loss": 0.5, "train-accuracy": 0.75})
      server.flush()

      status, content_type, body = self._get(server.port, "/metrics.json")
      self.assertEqual(status, 200)
      self.assertIn("application/json", content_type)
      payload = json.loads(body.decode("utf-8"))
      self.assertEqual(payload["status"], "Training")
      self.assertEqual(payload["latest_step"], 20)
      self.assertGreater(payload["steps_per_sec"], 0.0)
      self.assertGreaterEqual(payload["elapsed_seconds"], 0.0)
      self.assertEqual(
          payload["series"],
          {
              "train-loss": [[10, 0.8], [20, 0.5]],
              "valid-loss": [[10, 0.9]],
              "train-accuracy": [[20, 0.75]],
          },
      )

  def test_unknown_path_returns_404(self):
    with monitoring_server.MonitoringServer(port=0) as server:
      with self.assertRaises(urllib.error.HTTPError) as ctx:
        self._get(server.port, "/does-not-exist")
      self.assertEqual(ctx.exception.code, 404)

  def test_close_is_idempotent_and_stops_serving(self):
    server = monitoring_server.MonitoringServer(port=0)
    port = server.port
    server.close()
    server.close()
    with self.assertRaises(urllib.error.URLError):
      self._get(port, "/metrics.json")


if __name__ == "__main__":
  absltest.main()
