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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.util import util
import numpy as np


class TestUtilTest(absltest.TestCase):

  def test_format_duration_hours_minutes_seconds(self):
    self.assertEqual(util.format_duration(3665), "1h 1m 5s")
    self.assertEqual(util.format_duration(7200), "2h 0m 0s")
    self.assertEqual(util.format_duration(3600 + 60 * 30 + 15), "1h 30m 15s")

  def test_format_duration_minutes_seconds(self):
    self.assertEqual(util.format_duration(65), "1m 5s")
    self.assertEqual(util.format_duration(180), "3m 0s")
    self.assertEqual(util.format_duration(59), "59.00s")

  def test_format_duration_seconds(self):
    self.assertEqual(util.format_duration(56.32), "56.32s")
    self.assertEqual(util.format_duration(0.5), "0.50s")
    self.assertEqual(util.format_duration(0), "0.00s")
    self.assertEqual(util.format_duration(10.0), "10.00s")


class BatchTest(parameterized.TestCase):

  def test_batch_indices_generator_drop_remainder_false_no_shuffle(self):
    num_items = 10
    batch_size = 3
    generator = util.batch_indices_generator(
        items=num_items,
        batch_size=batch_size,
        drop_remainder=False,
        shuffle=False,
    )
    batches = list(generator)
    self.assertLen(batches, 4)
    self.assertEqual(batches[0].tolist(), [0, 1, 2])
    self.assertEqual(batches[1].tolist(), [3, 4, 5])
    self.assertEqual(batches[2].tolist(), [6, 7, 8])
    self.assertEqual(batches[3].tolist(), [9])

  def test_batch_indices_generator_drop_remainder_true_no_shuffle(self):
    num_items = 10
    batch_size = 3
    generator = util.batch_indices_generator(
        items=num_items,
        batch_size=batch_size,
        drop_remainder=True,
        shuffle=False,
    )
    batches = list(generator)
    self.assertLen(batches, 3)
    self.assertEqual(batches[0].tolist(), [0, 1, 2])
    self.assertEqual(batches[1].tolist(), [3, 4, 5])
    self.assertEqual(batches[2].tolist(), [6, 7, 8])

  def test_batch_indices_generator_shuffle(self):
    num_items = 10
    batch_size = 3
    generator = util.batch_indices_generator(
        items=num_items,
        batch_size=batch_size,
        drop_remainder=False,
        shuffle=True,
    )
    batches = list(generator)
    self.assertLen(batches, 4)
    all_elements = np.concatenate(batches)
    self.assertCountEqual(all_elements.tolist(), list(range(num_items)))

  def test_batch_indices_generator_num_items_less_than_batch_size(self):
    # drop_remainder=True
    generator = util.batch_indices_generator(
        items=2,
        batch_size=3,
        drop_remainder=True,
        shuffle=False,
    )
    batches = list(generator)
    self.assertEmpty(batches)

    # drop_remainder=False
    generator = util.batch_indices_generator(
        items=2,
        batch_size=3,
        drop_remainder=False,
        shuffle=False,
    )
    batches = list(generator)
    self.assertLen(batches, 1)
    self.assertEqual(batches[0].tolist(), [0, 1])

  def test_batch_indices_generator_empty(self):
    generator = util.batch_indices_generator(
        items=0,
        batch_size=3,
        drop_remainder=False,
        shuffle=False,
    )
    batches = list(generator)
    self.assertEmpty(batches)

  def test_batch_indices_generator_provided_items(self):
    generator = util.batch_indices_generator(
        items=np.array([10, 11, 12, 13, 14]),
        batch_size=2,
        drop_remainder=False,
        shuffle=False,
    )
    batches = list(generator)
    self.assertLen(batches, 3)
    self.assertEqual(batches[0].tolist(), [10, 11])
    self.assertEqual(batches[1].tolist(), [12, 13])
    self.assertEqual(batches[2].tolist(), [14])

  @parameterized.named_parameters(
      ("no_drop_remainder", 10, 3, False, 4),
      ("drop_remainder", 10, 3, True, 3),
      ("no_drop_remainder_exact", 9, 3, False, 3),
      ("drop_remainder_exact", 9, 3, True, 3),
      ("items_less_than_batch_size", 2, 3, False, 1),
      ("items_less_than_batch_size_drop_remainder", 2, 3, True, 0),
      ("no_items", 0, 3, False, 0),
      ("items_array", np.array([1, 2, 3, 4, 5]), 2, False, 3),
      ("items_array_drop_remainder", np.array([1, 2, 3, 4, 5]), 2, True, 2),
  )
  def test_num_batches(self, items, batch_size, drop_remainder, expected):
    self.assertEqual(
        util.num_batches(
            items=items, batch_size=batch_size, drop_remainder=drop_remainder
        ),
        expected,
    )


class SplitTrainValidTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("basic_split", 10, 0.2, 1, 2, 8),
      ("zero_ratio", 10, 0.0, 1, 0, 10),
      ("one_ratio", 10, 1.0, 1, 10, 0),
      ("ensure_at_least_one", 3, 0.1, 1, 1, 2),
      ("ensure_at_least_batch_size", 10, 0.1, 2, 2, 8),
  )
  def test_split_ratios(
      self,
      num_values,
      validation_ratio,
      batch_size,
      expected_valid,
      expected_train,
  ):
    train_idxs, valid_idxs = util.split_train_valid(
        num_values, validation_ratio, random_seed=42, batch_size=batch_size
    )
    self.assertLen(valid_idxs, expected_valid)
    self.assertLen(train_idxs, expected_train)
    all_idxs = np.concatenate([train_idxs, valid_idxs])
    self.assertCountEqual(all_idxs.tolist(), list(range(num_values)))

  @parameterized.named_parameters(
      ("cap_by_max", 10, 0.5, 1, 2, 2, 8),
      ("not_capped_by_max", 10, 0.2, 1, 5, 2, 8),
      ("cap_below_batch_size", 10, 0.5, 2, 1, 1, 9),
  )
  def test_split_max_num_valid_examples(
      self,
      num_values,
      validation_ratio,
      batch_size,
      max_num_valid_examples,
      expected_valid,
      expected_train,
  ):
    train_idxs, valid_idxs = util.split_train_valid(
        num_values,
        validation_ratio,
        random_seed=42,
        batch_size=batch_size,
        max_num_valid_examples=max_num_valid_examples,
    )
    self.assertLen(valid_idxs, expected_valid)
    self.assertLen(train_idxs, expected_train)
    all_idxs = np.concatenate([train_idxs, valid_idxs])
    self.assertCountEqual(all_idxs.tolist(), list(range(num_values)))

  @parameterized.named_parameters(
      (
          "random",
          lambda max_valid: util.split_train_valid(
              10, 0.5, random_seed=42, max_num_valid_examples=max_valid
          ),
      ),
      (
          "temporal",
          lambda max_valid: util.split_train_valid_temporal(
              np.arange(10), 0.5, max_num_valid_examples=max_valid
          ),
      ),
  )
  @mock.patch("dgf.src.util.util.log.warning")
  def test_truncation_warning_mentions_training_set(
      self, split_fn, mock_warning
  ):
    train_idxs, valid_idxs = split_fn(2)
    self.assertLen(valid_idxs, 2)
    self.assertLen(train_idxs, 8)
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0] % mock_warning.call_args[0][1:]
    self.assertIn("truncated from 5 to 2 examples", message)
    self.assertIn("(max_num_valid_examples)", message)
    self.assertIn("extra examples are used for training instead", message)
    self.assertNotIn("`", message)

  @mock.patch("dgf.src.util.util.log.warning")
  def test_no_truncation_warning(self, mock_warning):
    util.split_train_valid(10, 0.2, random_seed=42, max_num_valid_examples=5)
    mock_warning.assert_not_called()

  def test_randomness_and_consistency(self):
    num_values = 100
    validation_ratio = 0.2

    # Consistency
    train_idxs1, valid_idxs1 = util.split_train_valid(
        num_values, validation_ratio, random_seed=42
    )
    train_idxs2, valid_idxs2 = util.split_train_valid(
        num_values, validation_ratio, random_seed=42
    )
    np.testing.assert_array_equal(train_idxs1, train_idxs2)
    np.testing.assert_array_equal(valid_idxs1, valid_idxs2)

    # Different seeds
    train_idxs3, _ = util.split_train_valid(
        num_values, validation_ratio, random_seed=43
    )
    self.assertFalse(np.array_equal(train_idxs1, train_idxs3))

  @parameterized.named_parameters(
      ("too_few_values", 1, 0.5, 1),
      ("insufficient_for_batch", 3, 0.5, 2),
  )
  def test_invalid_inputs(self, num_values, validation_ratio, batch_size):
    with self.assertRaises(ValueError):
      util.split_train_valid(
          num_values, validation_ratio, random_seed=42, batch_size=batch_size
      )

  @parameterized.named_parameters(
      ("basic_split", 10, 0.2, 1, 2, 8),
      ("zero_ratio", 10, 0.0, 1, 0, 10),
      ("one_ratio", 10, 1.0, 1, 10, 0),
      ("ensure_at_least_one", 3, 0.1, 1, 1, 2),
      ("ensure_at_least_batch_size", 10, 0.1, 2, 2, 8),
  )
  def test_split_temporal_ratios(
      self,
      num_values,
      validation_ratio,
      batch_size,
      expected_valid,
      expected_train,
  ):
    creation_times = np.arange(num_values) * 10
    train_idxs, valid_idxs = util.split_train_valid_temporal(
        creation_times, validation_ratio, batch_size=batch_size
    )
    self.assertLen(valid_idxs, expected_valid)
    self.assertLen(train_idxs, expected_train)
    all_idxs = np.concatenate([train_idxs, valid_idxs])
    self.assertCountEqual(all_idxs.tolist(), list(range(num_values)))
    if expected_train > 0 and expected_valid > 0:
      self.assertLessEqual(
          np.max(creation_times[train_idxs]), np.min(creation_times[valid_idxs])
      )

  def test_split_temporal_ordering(self):
    creation_times = np.array([100, 10, 50, 20, 80, 40], dtype=np.int64)
    # Sorted indices by time: [1 (10), 3 (20), 5 (40), 2 (50), 4 (80), 0 (100)]
    train_idxs, valid_idxs = util.split_train_valid_temporal(
        creation_times, validation_ratio=2 / 6, batch_size=1
    )
    np.testing.assert_array_equal(train_idxs, np.array([1, 3, 5, 2]))
    np.testing.assert_array_equal(valid_idxs, np.array([4, 0]))
    self.assertLessEqual(
        np.max(creation_times[train_idxs]), np.min(creation_times[valid_idxs])
    )

  def test_split_temporal_stable_sort(self):
    creation_times = np.array([10, 20, 10, 20], dtype=np.int64)
    # Indices 0 and 2 have time 10; indices 1 and 3 have time 20.
    # Stable sort order: [0, 2, 1, 3]
    train_idxs, valid_idxs = util.split_train_valid_temporal(
        creation_times, validation_ratio=0.5, batch_size=1
    )
    np.testing.assert_array_equal(train_idxs, np.array([0, 2]))
    np.testing.assert_array_equal(valid_idxs, np.array([1, 3]))

  def test_split_temporal_column_of_creation_times(self):
    # Same values as in test_split_temporal_ordering, with shape [N, 1].
    creation_times = np.array([[100], [10], [50], [20], [80], [40]])
    train_idxs, valid_idxs = util.split_train_valid_temporal(
        creation_times, validation_ratio=2 / 6
    )
    np.testing.assert_array_equal(train_idxs, np.array([1, 3, 5, 2]))
    np.testing.assert_array_equal(valid_idxs, np.array([4, 0]))

  @mock.patch("dgf.src.util.util.log.info")
  def test_split_temporal_column_of_creation_times_verbose(self, mock_info):
    util.split_train_valid_temporal(
        np.array([[1000], [1800000000], [1700000000], [2000]]),
        validation_ratio=0.5,
    )
    message = mock_info.call_args[0][0] % mock_info.call_args[0][1:]
    self.assertIn("split timestamp: 1700000000 (2023-11-14", message)

  @parameterized.named_parameters(
      ("two_columns", np.zeros((6, 2))),
      ("row", np.zeros((1, 6))),
      ("three_dimensions", np.zeros((6, 1, 1))),
      ("scalar", np.array(5)),
  )
  def test_split_temporal_invalid_shape(self, creation_times):
    with self.assertRaisesRegex(
        ValueError, r"creation_times must be of shape \[N\] or \[N, 1\]"
    ):
      util.split_train_valid_temporal(creation_times, validation_ratio=0.5)

  @parameterized.parameters(-0.1, 1.5, float("nan"))
  def test_invalid_validation_ratio(self, validation_ratio):
    with self.assertRaisesRegex(ValueError, "must be between 0 and 1"):
      util.split_train_valid(10, validation_ratio, random_seed=42)
    with self.assertRaisesRegex(ValueError, "must be between 0 and 1"):
      util.split_train_valid_temporal(np.arange(10), validation_ratio)

  @parameterized.named_parameters(
      ("cap_by_max", 10, 0.5, 1, 2, 2, 8),
      ("not_capped_by_max", 10, 0.2, 1, 5, 2, 8),
      ("cap_below_batch_size", 10, 0.5, 2, 1, 1, 9),
  )
  def test_split_temporal_max_num_valid_examples(
      self,
      num_values,
      validation_ratio,
      batch_size,
      max_num_valid_examples,
      expected_valid,
      expected_train,
  ):
    creation_times = np.arange(num_values)
    train_idxs, valid_idxs = util.split_train_valid_temporal(
        creation_times,
        validation_ratio,
        batch_size=batch_size,
        max_num_valid_examples=max_num_valid_examples,
    )
    self.assertLen(valid_idxs, expected_valid)
    self.assertLen(train_idxs, expected_train)
    all_idxs = np.concatenate([train_idxs, valid_idxs])
    self.assertCountEqual(all_idxs.tolist(), list(range(num_values)))

  @parameterized.named_parameters(
      ("too_few_values", 1, 0.5, 1),
      ("insufficient_for_batch", 3, 0.5, 2),
  )
  def test_split_temporal_invalid_inputs(
      self, num_values, validation_ratio, batch_size
  ):
    creation_times = np.arange(num_values)
    with self.assertRaises(ValueError):
      util.split_train_valid_temporal(
          creation_times, validation_ratio, batch_size=batch_size
      )

  @mock.patch("dgf.src.util.util.log.info")
  def test_split_temporal_verbose(self, mock_info):
    creation_times = np.array([1000, 2000, 1700000000, 1800000000])
    util.split_train_valid_temporal(creation_times, validation_ratio=0.5)
    mock_info.assert_called_once()
    message = mock_info.call_args[0][0] % mock_info.call_args[0][1:]
    self.assertIn("2 training items", message)
    self.assertIn("2 validation items", message)
    self.assertIn("1700000000", message)
    self.assertIn("2023-11-14 22:13:20 UTC", message)

  @parameterized.named_parameters(
      (
          "microseconds",
          np.array([1_600_000_000_000_000, 1_700_000_000_000_000]),
      ),
      ("overflow_float", np.array([1.0, 1e30])),
      ("string_values", np.array(["2020-01-01", "2021-01-01"])),
  )
  @mock.patch("dgf.src.util.util.log.info")
  def test_split_temporal_verbose_non_seconds_timestamp(
      self, creation_times, mock_info
  ):
    util.split_train_valid_temporal(creation_times, validation_ratio=0.5)
    mock_info.assert_called_once()
    message = mock_info.call_args[0][0] % mock_info.call_args[0][1:]
    self.assertIn("1 training items", message)
    self.assertIn("1 validation items", message)
    self.assertIn("not a Unix timestamp in seconds", message)

  @mock.patch("dgf.src.util.util.log.info")
  def test_split_temporal_verbose_false(self, mock_info):
    creation_times = np.array([1000, 2000, 1700000000, 1800000000])
    util.split_train_valid_temporal(
        creation_times, validation_ratio=0.5, verbose=False
    )
    mock_info.assert_not_called()


class PrefetchIteratorTest(absltest.TestCase):

  def test_prefetch_basic(self):
    items = list(range(10))
    prefetched = list(util.prefetch_iterator(iter(items), prefetch_size=2))
    self.assertEqual(prefetched, items)

  def test_prefetch_disabled(self):
    items = list(range(5))
    self.assertEqual(
        list(util.prefetch_iterator(iter(items), prefetch_size=0)), items
    )

  def test_prefetch_error_propagation(self):
    def failing_iterator():
      yield 1
      yield 2
      raise RuntimeError("Failure in iterator")

    it = util.prefetch_iterator(failing_iterator(), prefetch_size=2)
    self.assertEqual(next(it), 1)
    self.assertEqual(next(it), 2)
    with self.assertRaises(RuntimeError):
      next(it)


class LookaheadIteratorTest(absltest.TestCase):

  def test_lookahead_basic(self):
    items = list(range(10))
    self.assertEqual(list(util.lookahead_iterator(iter(items))), items)
    self.assertEqual(
        list(util.lookahead_iterator(iter(items), lookahead=3)), items
    )

  def test_lookahead_short_and_empty(self):
    self.assertEqual(list(util.lookahead_iterator(iter([1]), lookahead=3)), [1])
    self.assertEqual(list(util.lookahead_iterator(iter([]))), [])

  def test_lookahead_fetches_next_before_yield(self):
    num_fetched = 0

    def counting_iterator():
      nonlocal num_fetched
      for i in range(4):
        num_fetched += 1
        yield i

    it = util.lookahead_iterator(counting_iterator(), lookahead=1)
    self.assertEqual(next(it), 0)
    self.assertEqual(num_fetched, 2)
    self.assertEqual(next(it), 1)
    self.assertEqual(num_fetched, 3)
    self.assertEqual(list(it), [2, 3])
    self.assertEqual(num_fetched, 4)


if __name__ == "__main__":
  absltest.main()
