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

"""Clustering and 2d projection of embeddings.

Main entry points:
  - kmeans and closest_centroid: Group embeddings into clusters.
  - umap: Projects embeddings in 2 dimensions for plotting.
"""

import numpy as np
from sklearn import cluster as sklearn_cluster
import umap as umap_lib

# The best of several random initializations of k-means is kept.
_NUM_KMEANS_INITIALIZATIONS = 5
# Exact k-means is used up to this size; mini-batch k-means above it.
_EXACT_KMEANS_MAX_NODES = 50_000
_MINIBATCH_KMEANS_BATCH_SIZE = 4096
# Number of rows processed at once by closest_centroid.
_CLOSEST_CENTROID_BATCH_SIZE = 100_000
# Minimum number of rows for UMAP spectral initialization.
_UMAP_MIN_SPECTRAL_ROWS = 5


def closest_centroid(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
  """Finds the closest centroid of each row of x.

  Args:
    x: Matrix of shape [N, D].
    centroids: Matrix of shape [num_clusters, D].

  Returns:
    The index of the closest centroid of each row, of shape [N].
  """
  # The distances lose precision when the rows are far from the origin.
  center = centroids.mean(axis=0)
  centered_centroids = centroids - center
  centroid_norms = (centered_centroids**2).sum(axis=1)[None, :]
  result = np.empty(len(x), dtype=np.intp)
  for start in range(0, len(x), _CLOSEST_CENTROID_BATCH_SIZE):
    end = start + _CLOSEST_CENTROID_BATCH_SIZE
    chunk = x[start:end] - center
    # The squared norm of the rows does not change the closest centroid.
    result[start:end] = np.argmin(
        centroid_norms - 2.0 * (chunk @ centered_centroids.T), axis=1
    )
  return result


def kmeans(x: np.ndarray, num_clusters: int, random_seed: int) -> np.ndarray:
  """Clusters the rows of x with k-means.

  Uses exact k-means for up to 50,000 rows and mini-batch k-means above that.
  Use closest_centroid to get the cluster of each row.

  Args:
    x: Matrix of shape [N, D].
    num_clusters: Number of clusters.
    random_seed: Seed of the initializations.

  Returns:
    The centroids of the clusters, of shape [num_clusters, D].
  """
  if num_clusters < 1 or num_clusters > len(x):
    raise ValueError(
        "num_clusters must be between 1 and the number of rows"
        f" ({len(x)}). Got {num_clusters}."
    )
  # The distances lose precision when the rows are far from the origin.
  center = x.mean(axis=0)
  centered = x - center
  if len(x) <= _EXACT_KMEANS_MAX_NODES:
    model = sklearn_cluster.KMeans(
        n_clusters=num_clusters,
        n_init=_NUM_KMEANS_INITIALIZATIONS,
        random_state=random_seed,
    )
  else:
    model = sklearn_cluster.MiniBatchKMeans(
        n_clusters=num_clusters,
        n_init=_NUM_KMEANS_INITIALIZATIONS,
        batch_size=_MINIBATCH_KMEANS_BATCH_SIZE,
        random_state=random_seed,
    )
  model.fit(centered)
  return np.asarray(model.cluster_centers_, dtype=x.dtype) + center


def umap(
    x: np.ndarray,
    random_seed: int,
    *,
    n_neighbors: int = 15,
) -> np.ndarray:
  """Projects the rows of x in 2 dimensions with UMAP.

  Args:
    x: Matrix of shape [N, D], with at least 2 rows.
    random_seed: Seed of the projection.
    n_neighbors: Number of nearest neighbors used to build the local manifold.
      Capped to N - 1.

  Returns:
    The 2d projection of the rows, of shape [N, 2].
  """
  if len(x) < 2:
    raise ValueError(f"UMAP needs at least 2 rows. Got {len(x)}.")
  if n_neighbors < 2:
    raise ValueError(f"n_neighbors must be at least 2. Got {n_neighbors}.")
  if np.all(x == x[0]):
    # Identical rows have zero pairwise distances and break spectral init.
    return np.zeros((len(x), 2), dtype=np.float32)
  if len(x) == 2:
    # umap-learn requires n_neighbors >= 2 and n_neighbors < len(x).
    return np.array([[-0.5, 0.0], [0.5, 0.0]], dtype=np.float32)
  effective_neighbors = min(n_neighbors, len(x) - 1)
  init = "spectral" if len(x) >= _UMAP_MIN_SPECTRAL_ROWS else "random"
  reducer = umap_lib.UMAP(
      n_components=2,
      n_neighbors=effective_neighbors,
      init=init,
      random_state=random_seed,
      n_jobs=1,
  )
  projection = reducer.fit_transform(np.asarray(x, dtype=np.float32))
  return np.asarray(projection, dtype=np.float32)
