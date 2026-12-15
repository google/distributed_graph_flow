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

"""Tests for the simple flax train loop."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax import flax_train
from dgf.src.learning.jax import metric_writer as metric_writer_lib
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp


class SimpleModel(nn.Module):
  hidden_dim: int

  @nn.compact
  def __call__(self, x, training: bool = False):
    return nn.Dense(self.hidden_dim)(x)


def dataset_iterator(num_steps: int | None, batch_size: int = 4, dim: int = 8):
  example = {
      "data": np.random.normal(size=(batch_size, dim)).astype(np.float32),
      "label": np.random.randint(2, size=(batch_size,), dtype=np.int32),
  }
  if num_steps is None:
    while True:
      yield example
  else:
    for _ in range(num_steps):
      yield example


class FlaxTrainTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="no_jit", batch_size=4, jit=False),
      dict(testcase_name="with_jit", batch_size=2, jit=True),
  )
  def test_basic(self, batch_size, jit: bool):
    work_dir = self.create_tempdir()

    def train_step(params, opt_state, batch, rng_key):

      def loss_fn(params, x, y, rng_key):
        logits = model.apply(
            params, x, training=True, rngs={"dropout": rng_key}
        )
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        return jnp.mean(loss)

      loss, grads = jax.value_and_grad(loss_fn, has_aux=False)(
          params, batch["data"], batch["label"], rng_key
      )
      updates, opt_state = opt.update(grads, opt_state, params)
      params = optax.apply_updates(params, updates)
      return params, opt_state, {"loss": loss, "accuracy": jnp.array(1.0)}

    if jit:
      train_step = jax.jit(train_step)

    @jax.jit
    def valid_step(params, opt_state, batch):
      return {"loss": jnp.array(0.1), "accuracy": jnp.array(0.5)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)
    steps = 10
    result = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(
            num_steps=None, batch_size=batch_size
        ),
        train_log_every_n_steps=3,
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=steps,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        valid_every_n_steps=5,
        valid_step=valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(
            num_steps=10, batch_size=batch_size
        ),
    )

    self.assertTrue(
        os.path.exists(os.path.join(work_dir.full_path, "checkpoints"))
    )

    self.assertEqual([l.step for l in result.train_logs], [3, 6, 9])
    self.assertEqual(
        set(result.train_logs[-1].metrics.keys()), set(["accuracy", "loss"])
    )

    self.assertEqual([l.step for l in result.valid_logs], [5, 10])
    self.assertEqual(
        set(result.valid_logs[-1].metrics.keys()), set(["accuracy", "loss"])
    )
    self.assertEqual(
        result.stop_reason, flax_train.StopReason.MAX_NUM_TRAIN_STEPS
    )

  def _train_with_constant_loss(self, **kwargs) -> flax_train.TrainResult:
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    return flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step,
        dummy_data_fn=lambda x: x["data"],
        rng_key=jax.random.PRNGKey(42),
        **kwargs,
    )

  def test_stop_reason_dataset_exhausted(self):
    result = self._train_with_constant_loss(
        dataset_iterator=dataset_iterator(num_steps=5),
        num_train_steps=100,
    )
    self.assertEqual(
        result.stop_reason, flax_train.StopReason.DATASET_EXHAUSTED
    )

  def test_stop_reason_max_training_time(self):
    result = self._train_with_constant_loss(
        dataset_iterator=dataset_iterator(num_steps=None),
        num_train_steps=100,
        max_training_time_seconds=-1,
    )
    self.assertEqual(result.stop_reason, flax_train.StopReason.MAX_TRAINING_TIME)

  def test_early_stopping(self):
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    def valid_step(params, opt_state, batch):
      return {"loss": jnp.array(0.5)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    es_config = early_stopping_monitor.EarlyStoppingMonitorConfig(
        patience=1, min_improvement=0.1
    )

    result = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=100,
        rng_key=jax.random.PRNGKey(42),
        valid_every_n_steps=10,
        valid_step=valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=2),
        early_stopping=es_config,
    )

    # Should validate at 10, then 20 and break out.
    self.assertEqual([l.step for l in result.valid_logs], [10, 20])
    self.assertEqual(result.stop_reason, flax_train.StopReason.EARLY_STOPPING)

  def test_nan_in_training_metrics(self):
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(jnp.nan)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    with self.assertRaisesRegex(
        ValueError, "Training metric 'loss' became NaN"
    ):
      flax_train.train(
          model=model,
          opt=opt,
          train_step=train_step,
          dataset_iterator=dataset_iterator(num_steps=None),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=10,
          rng_key=jax.random.PRNGKey(42),
          train_log_every_n_steps=1,
      )

  def test_nan_in_valid_metrics(self):
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    def valid_step(params, opt_state, batch):
      return {"loss": jnp.array(jnp.nan)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    with self.assertRaisesRegex(
        ValueError, "Validation metric 'loss' became NaN"
    ):
      flax_train.train(
          model=model,
          opt=opt,
          train_step=train_step,
          dataset_iterator=dataset_iterator(num_steps=None),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=10,
          rng_key=jax.random.PRNGKey(42),
          valid_every_n_steps=2,
          valid_step=valid_step,
          valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=2),
      )

  def test_resume_from_checkpoint(self):
    work_dir = self.create_tempdir()

    def train_step(params, opt_state, batch, rng_key):
      def loss_fn(params, x, y, rng_key):
        logits = model.apply(
            params, x, training=True, rngs={"dropout": rng_key}
        )
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        return jnp.mean(loss)

      loss, grads = jax.value_and_grad(loss_fn, has_aux=False)(
          params, batch["data"], batch["label"], rng_key
      )
      updates, opt_state = opt.update(grads, opt_state, params)
      params = optax.apply_updates(params, updates)
      return params, opt_state, {"loss": loss, "accuracy": jnp.array(1.0)}

    train_step = jax.jit(train_step)

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    # First run: train 5 steps
    flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=5,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
    )

    # Second run: resume from checkpoint and train to step 10
    result_resumed = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=10,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
    )

    self.assertIsNotNone(result_resumed.model_params)
    self.assertIsNotNone(result_resumed.opt_state)

  def test_checkpoint_skipped_while_save_in_progress(self):
    work_dir = self.create_tempdir()

    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(0.5)}

    checkpoint_manager = ocp.CheckpointManager(
        os.path.join(work_dir.full_path, "checkpoints"),
        options=ocp.CheckpointManagerOptions(
            max_to_keep=10, create=True, enable_async_checkpointing=True
        ),
    )
    # Simulates a slow (e.g. remote file system) save that is never finished
    # when the next periodic checkpoint is due.
    with mock.patch.object(
        checkpoint_manager, "is_saving_in_progress", return_value=True
    ):
      flax_train.train(
          model=SimpleModel(hidden_dim=8),
          opt=optax.adam(1e-3),
          train_step=train_step,
          dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=10,
          checkpoint_every_n_steps=2,
          checkpoint_manager=checkpoint_manager,
          rng_key=jax.random.PRNGKey(42),
      )

    # The periodic checkpoints are skipped instead of blocking the training.
    # Only the final checkpoint is saved.
    self.assertEqual(checkpoint_manager.all_steps(), [10])

  def test_checkpoint_every_n_minutes_and_final_checkpoint(self):
    work_dir_default = self.create_tempdir()
    work_dir_periodic = self.create_tempdir()

    checkpoint_manager_default = ocp.CheckpointManager(
        os.path.join(work_dir_default.full_path, "checkpoints"),
        options=ocp.CheckpointManagerOptions(
            max_to_keep=10, create=True, enable_async_checkpointing=True
        ),
    )

    def train_step(params, opt_state, batch, rng_key):
      del batch, rng_key
      return params, opt_state, {"loss": jnp.array(0.5)}

    # With default checkpoint_every_n_minutes=10.0, a fast 5-step run only
    # writes the final checkpoint at step 5.
    flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=5,
        checkpoint_manager=checkpoint_manager_default,
        rng_key=jax.random.PRNGKey(42),
    )
    self.assertEqual(checkpoint_manager_default.all_steps(), [5])

    # With checkpoint_every_n_minutes=0.0, periodic checkpoints trigger on
    # every step once any in-flight save finishes.
    checkpoint_manager_periodic = ocp.CheckpointManager(
        os.path.join(work_dir_periodic.full_path, "checkpoints"),
        options=ocp.CheckpointManagerOptions(
            max_to_keep=10, create=True, enable_async_checkpointing=True
        ),
    )

    def train_step_wait(params, opt_state, batch, rng_key):
      del batch, rng_key
      checkpoint_manager_periodic.wait_until_finished()
      return params, opt_state, {"loss": jnp.array(0.5)}

    flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step_wait,
        dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=3,
        checkpoint_every_n_minutes=0.0,
        checkpoint_manager=checkpoint_manager_periodic,
        rng_key=jax.random.PRNGKey(42),
    )
    self.assertEqual(checkpoint_manager_periodic.all_steps(), [1, 2, 3])

  def test_resume_from_old_checkpoint_format(self):
    """Verifies backward compatibility with old checkpoints (only params and opt_state)."""
    work_dir = self.create_tempdir()
    ckpt_dir = os.path.join(work_dir.full_path, "checkpoints")

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)
    dummy_input = np.random.normal(size=(4, 8)).astype(np.float32)
    init_params = model.init(jax.random.PRNGKey(0), dummy_input)
    init_opt_state = opt.init(init_params["params"])

    # Simulate an old checkpoint containing ONLY 'params' and 'opt_state'
    mngr = ocp.CheckpointManager(
        ckpt_dir,
        ocp.PyTreeCheckpointer(),
        options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
    )
    mngr.save(5, {"params": init_params, "opt_state": init_opt_state})
    mngr.wait_until_finished()

    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(0.5)}

    es_config = early_stopping_monitor.EarlyStoppingMonitorConfig(patience=5)

    result = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None, batch_size=4),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=10,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        early_stopping=es_config,
    )

    self.assertIsNotNone(result.model_params)
    self.assertIsNotNone(result.opt_state)

  def test_resume_with_early_stopping(self):
    work_dir = self.create_tempdir()

    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    # Valid step returns loss 1.0 (no improvement)
    def valid_step(params, opt_state, batch):
      return {"loss": jnp.array(1.0)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    es_config = early_stopping_monitor.EarlyStoppingMonitorConfig(
        patience=4, min_improvement=0.1
    )

    # First run: train 4 steps with checkpoint at step 2 and validation every 2 steps
    # At step 2: valid loss = 1.0 (best_loss=1.0, patience=0), checkpoint saved with es_state.
    # At step 4: valid loss = 1.0 (patience=1), checkpoint saved with es_state.
    # At completion of run 1: final validation at step 4 runs (patience=2).
    flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=4,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        checkpoint_every_n_steps=2,
        valid_every_n_steps=2,
        valid_step=valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=2),
        early_stopping=es_config,
    )

    # Second run: resume from step 4 (resuming patience=2).
    # At step 6: valid loss = 1.0 (patience=3).
    # At step 8: valid loss = 1.0 (patience=4 >= patience limit -> triggers early stopping).
    result_resumed = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=20,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        checkpoint_every_n_steps=2,
        valid_every_n_steps=2,
        valid_step=valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=2),
        early_stopping=es_config,
    )

    # Early stopping should have triggered at step 10 with validations at steps 6, 8, 10
    self.assertEqual([l.step for l in result_resumed.valid_logs], [6, 8, 10])

  def test_restore_checkpoint_empty_manager(self):
    work_dir = self.create_tempdir()
    ckpt_dir = os.path.join(work_dir.full_path, "checkpoints")
    mngr = ocp.CheckpointManager(
        ckpt_dir,
        ocp.PyTreeCheckpointer(),
        options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
    )
    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)
    dummy_input = np.random.normal(size=(4, 8)).astype(np.float32)
    init_params = model.init(jax.random.PRNGKey(0), dummy_input)
    init_opt_state = opt.init(init_params["params"])
    rng_key = jax.random.PRNGKey(42)

    target_state = flax_train.CheckpointState(
        model_params=init_params,
        opt_state=init_opt_state,
        rng_key=rng_key,
        step=0,
    )
    restored = flax_train._restore_checkpoint(
        checkpoint_manager=mngr,
        target=target_state,
    )
    self.assertIsNone(restored)

  def test_save_and_restore_checkpoint(self):
    work_dir = self.create_tempdir()
    ckpt_dir = os.path.join(work_dir.full_path, "checkpoints")
    mngr = ocp.CheckpointManager(
        ckpt_dir,
        ocp.PyTreeCheckpointer(),
        options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
    )
    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)
    dummy_input = np.random.normal(size=(4, 8)).astype(np.float32)
    init_params = model.init(jax.random.PRNGKey(0), dummy_input)
    init_opt_state = opt.init(init_params["params"])
    rng_key = jax.random.PRNGKey(123)

    es_monitor = early_stopping_monitor.EarlyStoppingMonitor(
        early_stopping_monitor.EarlyStoppingMonitorConfig(patience=5)
    )
    es_monitor.add_loss(5, 0.42, init_params)

    save_state = flax_train.CheckpointState(
        model_params=init_params,
        opt_state=init_opt_state,
        rng_key=rng_key,
        step=5,
        es_state=es_monitor.get_state(),
    )
    flax_train._save_checkpoint(
        checkpoint_manager=mngr,
        state=save_state,
    )
    mngr.wait_until_finished()

    target_state = flax_train.CheckpointState(
        model_params=init_params,
        opt_state=init_opt_state,
        rng_key=jax.random.PRNGKey(0),
        step=0,
        es_state=es_monitor.get_template_state(init_params),
    )
    restored = flax_train._restore_checkpoint(
        checkpoint_manager=mngr,
        target=target_state,
    )
    self.assertIsNotNone(restored)
    self.assertEqual(restored.step, 5)
    self.assertTrue(jnp.array_equal(restored.rng_key, rng_key))
    self.assertIsNotNone(restored.es_state)
    self.assertEqual(restored.es_state["best_loss"], 0.42)
    self.assertEqual(restored.es_state["best_step"], 5)

  def test_train_without_clu(self):
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    working_path = self.create_tempdir().full_path
    with mock.patch.object(
        metric_writer_lib.clu_metric_writers,
        "is_available",
        return_value=False,
    ):
      result = flax_train.train(
          model=SimpleModel(hidden_dim=8),
          opt=optax.adam(1e-3),
          train_step=train_step,
          dataset_iterator=dataset_iterator(num_steps=None),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=2,
          rng_key=jax.random.PRNGKey(42),
          working_path=working_path,
          train_log_every_n_steps=1,
      )
    self.assertLen(result.train_logs, 2)
    self.assertFalse(os.path.exists(os.path.join(working_path, "summary")))

  def test_aot_compile_and_prefetch(self):
    @jax.jit
    def train_step(params, opt_state, batch, rng_key):
      return params, opt_state, {"loss": jnp.array(1.0)}

    model = SimpleModel(hidden_dim=8)
    opt = optax.adam(1e-3)

    result = flax_train.train(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=5,
        rng_key=jax.random.PRNGKey(42),
        aot_compile=True,
        prefetch=2,
    )
    self.assertEqual(
        result.model_params["params"]["Dense_0"]["kernel"].shape, (8, 8)
    )

  def test_one_sided_valid_args_raise(self):
    def valid_step(params, opt_state, batch):
      del params, opt_state, batch
      return {"loss": jnp.array(0.5)}

    with self.assertRaisesRegex(
        ValueError, "valid_step and valid_dataset_iterator_fn"
    ):
      self._train_with_constant_loss(
          dataset_iterator=dataset_iterator(num_steps=2),
          num_train_steps=2,
          valid_step=valid_step,
      )

    with self.assertRaisesRegex(
        ValueError, "valid_step and valid_dataset_iterator_fn"
    ):
      self._train_with_constant_loss(
          dataset_iterator=dataset_iterator(num_steps=2),
          num_train_steps=2,
          valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=1),
      )

  def test_first_batch_not_dropped(self):
    seen_ids = []
    batches = [
        {
            "id": i,
            "data": np.full((4, 8), float(i), dtype=np.float32),
        }
        for i in range(5)
    ]

    def train_step(params, opt_state, batch, rng_key):
      del rng_key
      seen_ids.append(batch["id"])
      return params, opt_state, {"loss": jnp.array(1.0)}

    result = flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step,
        dataset_iterator=iter(batches),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=100,
        rng_key=jax.random.PRNGKey(42),
        prefetch=False,
    )
    self.assertEqual(seen_ids, [0, 1, 2, 3, 4])
    self.assertEqual(result.num_train_step, 5)
    self.assertEqual(
        result.stop_reason, flax_train.StopReason.DATASET_EXHAUSTED
    )

  def test_cleanup_on_exception_and_writer_ownership(self):
    closed = {"iter": False}

    class ClosableIterator:

      def __init__(self):
        self._inner = dataset_iterator(num_steps=None)

      def __iter__(self):
        return self

      def __next__(self):
        return next(self._inner)

      def close(self):
        closed["iter"] = True

    def nan_train_step(params, opt_state, batch, rng_key):
      del batch, rng_key
      return params, opt_state, {"loss": jnp.array(jnp.nan)}

    caller_writer = mock.MagicMock(spec=metric_writer_lib.MetricWriter)
    with self.assertRaisesRegex(
        ValueError, "Training metric 'loss' became NaN"
    ):
      flax_train.train(
          model=SimpleModel(hidden_dim=8),
          opt=optax.adam(1e-3),
          train_step=nan_train_step,
          dataset_iterator=ClosableIterator(),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=5,
          rng_key=jax.random.PRNGKey(42),
          train_log_every_n_steps=1,
          metric_writer=caller_writer,
          prefetch=False,
      )
    self.assertTrue(closed["iter"])
    caller_writer.flush.assert_called_once()
    caller_writer.close.assert_not_called()

    # Internally created default metric writer is flushed and closed on exit.
    default_writer = mock.MagicMock(spec=metric_writer_lib.MetricWriter)
    with mock.patch.object(
        metric_writer_lib,
        "create_default_metric_writer",
        return_value=default_writer,
    ):
      self._train_with_constant_loss(
          dataset_iterator=dataset_iterator(num_steps=None),
          num_train_steps=2,
      )
    default_writer.flush.assert_called_once()
    default_writer.close.assert_called_once()

  def test_resume_num_train_step_is_cumulative(self):
    work_dir = self.create_tempdir()
    self._train_with_constant_loss(
        dataset_iterator=dataset_iterator(num_steps=None),
        num_train_steps=4,
        working_path=work_dir.full_path,
    )
    resumed = self._train_with_constant_loss(
        dataset_iterator=dataset_iterator(num_steps=None),
        num_train_steps=7,
        working_path=work_dir.full_path,
    )
    self.assertEqual(resumed.num_train_step, 7)

  def test_checkpoint_before_first_validation_does_not_poison_es_state(self):
    work_dir = self.create_tempdir()
    es_config = early_stopping_monitor.EarlyStoppingMonitorConfig(patience=2)

    def train_step(params, opt_state, batch, rng_key):
      del batch, rng_key
      updated = jax.tree_util.tree_map(lambda x: x + 1.0, params)
      return updated, opt_state, {"loss": jnp.array(1.0)}

    # Stop at step 1 via exhaustion before validation (every 5 steps) runs, so
    # the step-1 checkpoint has never recorded a validation loss.
    flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=1),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=10,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        checkpoint_every_n_steps=1,
        valid_every_n_steps=5,
        early_stopping=es_config,
        prefetch=False,
    )

    # Resume with validation loss 2.0 (> template best_loss 0.0) and decreasing
    # loss; early stopping must not compare against a fake template best_loss=0.
    losses = iter([2.0, 1.5])

    def improving_valid_step(params, opt_state, batch):
      del params, opt_state, batch
      return {"loss": jnp.array(next(losses))}

    resumed = flax_train.train(
        model=SimpleModel(hidden_dim=8),
        opt=optax.adam(1e-3),
        train_step=train_step,
        dataset_iterator=dataset_iterator(num_steps=None),
        dummy_data_fn=lambda x: x["data"],
        num_train_steps=10,
        working_path=work_dir.full_path,
        rng_key=jax.random.PRNGKey(42),
        valid_every_n_steps=5,
        valid_step=improving_valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=1),
        early_stopping=es_config,
        prefetch=False,
    )
    self.assertEqual(
        resumed.stop_reason, flax_train.StopReason.MAX_NUM_TRAIN_STEPS
    )
    self.assertEqual(resumed.num_train_step, 10)

  def test_aot_compile_matches_non_aot_rng_stream(self):
    @jax.jit
    def train_step(params, opt_state, batch, rng_key):
      del batch
      noise = jax.random.normal(rng_key, ())
      updated = jax.tree_util.tree_map(lambda x: x + noise, params)
      return updated, opt_state, {"loss": jnp.array(1.0)}

    def run(aot_compile: bool):
      return flax_train.train(
          model=SimpleModel(hidden_dim=8),
          opt=optax.adam(1e-3),
          train_step=train_step,
          dataset_iterator=dataset_iterator(num_steps=5),
          dummy_data_fn=lambda x: x["data"],
          num_train_steps=4,
          rng_key=jax.random.PRNGKey(7),
          aot_compile=aot_compile,
          prefetch=False,
      )

    res_aot = run(aot_compile=True)
    res_jit = run(aot_compile=False)
    np.testing.assert_allclose(
        res_aot.model_params["params"]["Dense_0"]["kernel"],
        res_jit.model_params["params"]["Dense_0"]["kernel"],
    )

  def test_early_stopping_without_keep_best_param_reports_completed_step(self):
    def valid_step(params, opt_state, batch):
      del params, opt_state, batch
      return {"loss": jnp.array(1.0)}

    result = self._train_with_constant_loss(
        dataset_iterator=dataset_iterator(num_steps=None),
        num_train_steps=10,
        valid_every_n_steps=1,
        valid_step=valid_step,
        valid_dataset_iterator_fn=lambda: dataset_iterator(num_steps=1),
        early_stopping=early_stopping_monitor.EarlyStoppingMonitorConfig(
            patience=2
        ),
        early_stopping_keep_best_param=False,
    )
    self.assertEqual(result.stop_reason, flax_train.StopReason.EARLY_STOPPING)
    self.assertEqual(result.num_train_step, 3)

  def test_metric_accumulator(self):
    accumulator = flax_train.MetricAccumulator()
    self.assertEqual(accumulator.get_and_reset(), {})
    for value in [1.0, 2.0, 6.0]:
      accumulator.add({"a": jnp.asarray(value), "b": jnp.asarray(2 * value)})
    self.assertEqual(accumulator.get_and_reset(), {"a": 3.0, "b": 6.0})
    self.assertEqual(accumulator.get_and_reset(), {})

    # A single value.
    accumulator.add({"a": jnp.asarray(5.0)})
    self.assertEqual(accumulator.get_and_reset(), {"a": 5.0})

  def test_metric_accumulator_does_not_modify_values(self):
    accumulator = flax_train.MetricAccumulator()
    first_values = {"a": jnp.asarray(1.0)}
    accumulator.add(first_values)
    accumulator.add({"a": jnp.asarray(2.0)})
    self.assertEqual(first_values["a"], 1.0)
    self.assertEqual(accumulator.get_and_reset(), {"a": 1.5})

  def test_metric_accumulator_different_metrics(self):
    accumulator = flax_train.MetricAccumulator()
    accumulator.add({"a": jnp.asarray(1.0)})
    with self.assertRaises(ValueError):
      accumulator.add({"b": jnp.asarray(2.0)})

  def test_split_rng_key(self):
    rng_key = jax.random.PRNGKey(1)
    next_rng_key, step_key = flax_train._split_rng_key(rng_key)  # pylint: disable=protected-access
    expected_next_rng_key, expected_step_key = jax.random.split(rng_key, 2)
    np.testing.assert_array_equal(next_rng_key, expected_next_rng_key)
    np.testing.assert_array_equal(step_key, expected_step_key)

  def test_build_train_step_and_valid_step_with_batch_norm_and_streams(self):
    class _NormDropoutModel(nn.Module):
      batch_norm: bool = False
      dropout_rate: float = 0.0
      use_masking_rng: bool = False

      @nn.compact
      def __call__(self, batch, training: bool = False):
        x, _ = batch
        out = nn.Dense(1)(x)
        if self.batch_norm:
          out = nn.BatchNorm(use_running_average=not training)(out)
        if self.dropout_rate > 0.0:
          out = nn.Dropout(self.dropout_rate, deterministic=not training)(out)
        out = out[:, 0]
        if self.use_masking_rng:
          out = out + 0.1 * jax.random.normal(
              self.make_rng("masking"), out.shape
          )
        return out

    def compute_loss(predictions, batch):
      _, labels = batch
      loss = jnp.mean(jnp.square(predictions - labels))
      return loss, {"mean_pred": jnp.mean(predictions)}

    rng = np.random.RandomState(0)
    features = jnp.asarray(rng.randn(16, 3).astype(np.float32))
    labels = 2.0 * features[:, 0] - features[:, 1] + 1.0
    batch = (features, labels)

    # BatchNorm updates batch_stats and minimizes loss.
    model = _NormDropoutModel(batch_norm=True)
    opt = optax.sgd(0.05)
    variables = model.init(jax.random.PRNGKey(0), batch, training=True)
    opt_state = opt.init({"params": variables["params"]})
    train_step = flax_train.build_train_step(model, opt, compute_loss)
    valid_step = flax_train.build_valid_step(model, compute_loss)
    first_loss = None
    for step in range(15):
      variables, opt_state, metrics = train_step(
          variables, opt_state, batch, jax.random.PRNGKey(step)
      )
      if first_loss is None:
        first_loss = float(metrics["loss"])
    self.assertLess(float(metrics["loss"]), first_loss)
    self.assertIn("batch_stats", variables)
    valid_metrics = valid_step(variables, opt_state, batch)
    expected_preds = model.apply(variables, batch, training=False)
    expected_loss, _ = compute_loss(expected_preds, batch)
    np.testing.assert_allclose(valid_metrics["loss"], expected_loss, rtol=1e-6)

    # Multiple RNG streams split cleanly in train_step and fixed rngs work in
    # valid_step.
    multi_model = _NormDropoutModel(dropout_rate=0.5, use_masking_rng=True)
    multi_vars = multi_model.init(
        {
            "params": jax.random.PRNGKey(0),
            "dropout": jax.random.PRNGKey(1),
            "masking": jax.random.PRNGKey(2),
        },
        batch,
        training=True,
    )
    multi_opt_state = opt.init({"params": multi_vars["params"]})
    multi_train_step = flax_train.build_train_step(
        multi_model,
        opt,
        compute_loss,
        rng_streams=("dropout", "masking"),
    )
    _, _, m0 = multi_train_step(
        multi_vars, multi_opt_state, batch, jax.random.PRNGKey(7)
    )
    _, _, m1 = multi_train_step(
        multi_vars, multi_opt_state, batch, jax.random.PRNGKey(8)
    )
    self.assertNotAlmostEqual(float(m0["loss"]), float(m1["loss"]))

    fixed_rngs = {"masking": jax.random.PRNGKey(42)}
    multi_valid_step = flax_train.build_valid_step(
        multi_model, compute_loss, rngs=fixed_rngs
    )
    v0 = multi_valid_step(multi_vars, multi_opt_state, batch)
    v1 = multi_valid_step(multi_vars, multi_opt_state, batch)
    np.testing.assert_allclose(v0["loss"], v1["loss"], rtol=1e-6)


if __name__ == "__main__":
  absltest.main()
