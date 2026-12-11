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

"""Tests for the metric writers."""

import json
import os
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from dgf.src.learning.jax import metric_writer as metric_writer_lib
from dgf.src.util import monitoring_server as monitoring_server_lib


class FakeWriter:

  def __init__(self):
    self.scalars = []
    self.num_flushes = 0
    self.num_closes = 0

  def write_scalars(self, step, scalars):
    self.scalars.append((step, dict(scalars)))

  def flush(self):
    self.num_flushes += 1

  def close(self):
    self.num_closes += 1


class MetricWriterTest(absltest.TestCase):

  def test_logging_writer(self):
    with self.assertLogs(level="INFO") as logs:
      metric_writer_lib.LoggingWriter().write_scalars(5, {"b": 2.0, "a": 1.0})
    self.assertIn("[5] a=1.0, b=2.0", logs.output[0])

  def test_multi_writer(self):
    writer_1 = FakeWriter()
    writer_2 = FakeWriter()
    writer = metric_writer_lib.MultiWriter([writer_1, writer_2])
    writer.write_scalars(1, {"loss": 0.5})
    writer.flush()
    writer.close()
    for sub_writer in [writer_1, writer_2]:
      self.assertEqual(sub_writer.scalars, [(1, {"loss": 0.5})])
      self.assertEqual(sub_writer.num_flushes, 1)
      self.assertEqual(sub_writer.num_closes, 1)

  def test_default_writer_without_clu(self):
    working_path = self.create_tempdir().full_path
    with mock.patch.object(
        metric_writer_lib.clu_metric_writers,
        "is_available",
        return_value=False,
    ):
      writer = metric_writer_lib.create_default_metric_writer(
          working_path=working_path, export_metrics_to_xm=True
      )
    writer.write_scalars(1, {"loss": 0.5})
    writer.flush()
    self.assertFalse(os.path.exists(os.path.join(working_path, "summary")))

  def test_default_writer_with_clu(self):
    working_path = self.create_tempdir().full_path
    writer = metric_writer_lib.create_default_metric_writer(
        working_path=working_path, export_metrics_to_xm=False
    )
    writer.write_scalars(1, {"loss": 0.5})
    writer.flush()
    writer.close()
    self.assertNotEmpty(os.listdir(os.path.join(working_path, "summary")))

  def test_default_writer_with_monitoring_server(self):
    writer = metric_writer_lib.create_default_metric_writer(
        working_path=None, export_metrics_to_xm=False, monitoring_port=0
    )
    servers = [
        w
        for w in writer._writers
        if isinstance(w, monitoring_server_lib.MonitoringServer)
    ]
    self.assertLen(servers, 1)
    port = servers[0].port
    try:
      writer.set_status("Compiling model")
      writer.write_scalars(10, {"train-loss": 0.25})
      with urllib.request.urlopen(
          f"http://127.0.0.1:{port}/metrics.json", timeout=5
      ) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
      self.assertEqual(payload["status"], "Compiling model")
      self.assertEqual(payload["series"]["train-loss"], [[10, 0.25]])
    finally:
      writer.close()
    with self.assertRaises(urllib.error.URLError):
      urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics.json", timeout=5)

  def test_monitoring_server_not_started_if_other_writer_fails(self):
    working_path = self.create_tempdir().full_path
    with (
        mock.patch.object(
            metric_writer_lib.clu_metric_writers,
            "SummaryWriter",
            side_effect=ValueError("Invalid path"),
        ),
        mock.patch.object(
            monitoring_server_lib, "MonitoringServer"
        ) as mock_server,
    ):
      with self.assertRaises(ValueError):
        metric_writer_lib.create_default_metric_writer(
            working_path=working_path,
            export_metrics_to_xm=False,
            monitoring_port=0,
        )
    mock_server.assert_not_called()


if __name__ == "__main__":
  absltest.main()
