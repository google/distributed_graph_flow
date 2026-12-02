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

"""Tests for the clustering and projection of embeddings."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from dgf.src.analyse import embedding
import numpy as np


@dataclasses.dataclass
class _Groups:
  """Points in groups.

  Attributes:
    points: The points, of shape [N, D].
    groups: The group of each point, of shape [N].
  """

  points: np.ndarray
  groups: np.ndarray


def _make_groups() -> _Groups:
  """Creates 3 well separated groups of 50, 30 and 20 points in 5 dimensions."""
  rng = np.random.default_rng(0)
  groups = np.repeat([0, 1, 2], [50, 30, 20])
  centers = 10.0 * rng.normal(size=(3, 5))
  points = centers[groups] + 0.5 * rng.normal(size=(100, 5))
  return _Groups(points=points.astype(np.float32), groups=groups)


class EmbeddingTest(absltest.TestCase):

  def test_kmeans_recovers_separated_groups(self):
    data = _make_groups()
    centroids = embedding.kmeans(data.points, num_clusters=3, random_seed=1)
    self.assertEqual(centroids.shape, (3, 5))
    cluster_idxs = embedding.closest_centroid(data.points, centroids)
    self.assertCountEqual(np.bincount(cluster_idxs).tolist(), [50, 30, 20])
    for group in range(3):
      # All the points of a group are in the same cluster.
      self.assertLen(np.unique(cluster_idxs[data.groups == group]), 1)
    # Each centroid is the average of its cluster.
    for cluster_idx in range(3):
      np.testing.assert_allclose(
          centroids[cluster_idx],
          data.points[cluster_idxs == cluster_idx].mean(axis=0),
          rtol=1e-5,
      )

  def test_kmeans_as_many_clusters_as_points(self):
    points = _make_groups().points
    centroids = embedding.kmeans(points[:4], num_clusters=4, random_seed=0)
    self.assertCountEqual(
        embedding.closest_centroid(points[:4], centroids).tolist(), [0, 1, 2, 3]
    )

  def test_kmeans_invalid_num_clusters(self):
    points = _make_groups().points[:4]
    with self.assertRaisesRegex(ValueError, "num_clusters"):
      embedding.kmeans(points, num_clusters=0, random_seed=0)
    with self.assertRaisesRegex(ValueError, "num_clusters"):
      embedding.kmeans(points, num_clusters=5, random_seed=0)

  def test_kmeans_minibatch_path(self):
    data = _make_groups()
    with mock.patch.object(embedding, "_EXACT_KMEANS_MAX_NODES", 10):
      centroids = embedding.kmeans(data.points, num_clusters=3, random_seed=1)
    self.assertEqual(centroids.shape, (3, 5))
    cluster_idxs = embedding.closest_centroid(data.points, centroids)
    self.assertCountEqual(np.bincount(cluster_idxs).tolist(), [50, 30, 20])

  def test_closest_centroid(self):
    centroids = np.array([[0.0, 0.0], [10.0, 0.0]])
    points = np.array([[1.0, 1.0], [9.0, -3.0], [4.0, 0.0]])
    np.testing.assert_array_equal(
        embedding.closest_centroid(points, centroids), [0, 1, 0]
    )
    with mock.patch.object(embedding, "_CLOSEST_CENTROID_BATCH_SIZE", 2):
      np.testing.assert_array_equal(
          embedding.closest_centroid(points, centroids), [0, 1, 0]
      )

  def test_kmeans_groups_far_from_origin(self):
    # The distance between the groups is tiny compared to their norm.
    rng = np.random.default_rng(0)
    groups = np.repeat([0, 1], 2500)
    points = 100.0 + 0.02 * groups[:, None] + 0.002 * rng.normal(size=(5000, 4))
    points = points.astype(np.float32)
    centroids = embedding.kmeans(points, num_clusters=2, random_seed=0)
    cluster_idxs = embedding.closest_centroid(points, centroids)
    np.testing.assert_array_equal(np.bincount(cluster_idxs), [2500, 2500])
    for group in range(2):
      self.assertLen(np.unique(cluster_idxs[groups == group]), 1)
    np.testing.assert_allclose(
        np.sort(centroids[:, 0]), [100.0, 100.02], atol=1e-3
    )

  def test_umap_needs_two_rows(self):
    with self.assertRaisesRegex(ValueError, "at least 2 rows"):
      embedding.umap(np.zeros((1, 3), dtype=np.float32), random_seed=0)

  def test_umap_invalid_n_neighbors(self):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with self.assertRaisesRegex(ValueError, "n_neighbors"):
      embedding.umap(points, random_seed=0, n_neighbors=1)

  def test_umap_two_rows(self):
    points = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    projected = embedding.umap(points, random_seed=0)
    self.assertEqual(projected.shape, (2, 2))
    self.assertTrue(np.isfinite(projected).all())
    self.assertFalse(np.array_equal(projected[0], projected[1]))

  def test_umap_keeps_groups_together(self):
    data = _make_groups()
    projected = embedding.umap(data.points, random_seed=0)
    self.assertEqual(projected.shape, (100, 2))
    self.assertTrue(np.isfinite(projected).all())
    # Every point is closer to its own group center than to the other centers.
    centers = np.array([
        projected[data.groups == group].mean(axis=0) for group in range(3)
    ])
    closest = embedding.closest_centroid(projected, centers)
    self.assertGreater((closest == data.groups).mean(), 0.95)

  def test_umap_is_deterministic(self):
    points = _make_groups().points
    first = embedding.umap(points, random_seed=7)
    second = embedding.umap(points, random_seed=7)
    np.testing.assert_array_equal(first, second)

  def test_umap_few_points(self):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    projected = embedding.umap(points, random_seed=0)
    self.assertEqual(projected.shape, (3, 2))
    self.assertTrue(np.isfinite(projected).all())

  def test_umap_constant_points(self):
    points = np.full((10, 4), 2.5, dtype=np.float32)
    projected = embedding.umap(points, random_seed=0)
    np.testing.assert_array_equal(projected, np.zeros((10, 2), dtype=np.float32))

  def test_umap_single_dimension(self):
    points = np.arange(20, dtype=np.float32)[:, None]
    projected = embedding.umap(points, random_seed=0)
    self.assertEqual(projected.shape, (20, 2))
    self.assertTrue(np.isfinite(projected).all())


if __name__ == "__main__":
  absltest.main()
