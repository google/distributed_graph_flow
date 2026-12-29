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

"""Analysis of the embeddings of a NodeEmbeddingModel.

The nodes are grouped into clusters of close embeddings and projected in 2
dimensions. Each cluster is then described by the distribution of the node
features inside of it.

Main entry points:
  - analyze_embeddings: Runs the analysis. Called by model.analyze(graph).
  - EmbeddingAnalysis: Result of the analysis. Displayed as text in a terminal
    or as an interactive HTML report in a notebook (see
    embedding_analysis_report).
  - FeatureAnalysis: Distribution of one feature in the clusters.
"""

import copy
import dataclasses
import time

from dgf.src.analyse import embedding as embedding_lib
from dgf.src.analyse import schema as analyse_schema
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.io import feature_format
from dgf.src.util import log
import numpy as np
import pandas as pd

# Percentiles of a numerical feature computed in each cluster, indexed by the
# name of their column in FeatureAnalysis.distribution.
PERCENTILES = {"5%": 0.05, "25%": 0.25, "50%": 0.5, "75%": 0.75, "95%": 0.95}
# A categorical feature with more categories is described with its most
# frequent categories. The other categories are grouped.
_MAX_NUM_CATEGORIES = 10
# Maximum number of nodes used to compute the centroids of the clusters.
_MAX_NUM_KMEANS_NODES = 200_000


@dataclasses.dataclass(eq=False)
class FeatureAnalysis:
  """Distribution of a node feature in each cluster.

  Attributes:
    name: Name of the feature.
    semantic: How the feature is analyzed, NUMERICAL or CATEGORICAL.
    used_by_model: Whether the feature is an input of the model. For example, a
      label excluded from the training of the model is not.
    distribution: Distribution of the feature in each cluster, with one row per
      cluster and a last row, named "all", for all the nodes. For a numerical
      feature, the columns are the statistics count, mean, std, min, 5%, 25%,
      50%, 75%, 95% and max. For a categorical feature, the columns are the
      categories and the values are the fraction of the nodes of each category.
      NaN values are ignored.
    separability: How well the feature separates each cluster from the other
      nodes, indexed by cluster, between 0 (same distribution) and 1 (no
      overlap): the Kolmogorov-Smirnov statistic for a numerical feature, the
      total variation distance for a categorical feature. NaN if the cluster or
      the other nodes have no value.
    projected_values: Value of the feature for each node of
      EmbeddingAnalysis.projection. Categories are given by name, and NaN
      categories are None.
  """

  name: str
  semantic: schema_lib.FeatureSemantic
  used_by_model: bool
  distribution: pd.DataFrame
  separability: pd.Series
  projected_values: np.ndarray

  @property
  def summary(self) -> pd.DataFrame:
    """Extracts from distribution the values that summarize each cluster.

    Returns:
      A table with the same rows as distribution. A numerical feature has one
      column, named after the feature, with its average. A categorical feature
      has one column for each category, named feature=category, with the
      fraction of the nodes of this category.
    """
    if self.semantic == schema_lib.FeatureSemantic.NUMERICAL:
      return self.distribution[["mean"]].rename(columns={"mean": self.name})
    elif self.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
      fractions = self.distribution
      if fractions.shape[1] == 2:
        # The first category of a binary feature mirrors the second one.
        fractions = fractions.iloc[:, 1:]
      return fractions.add_prefix(f"{self.name}=")
    else:
      raise ValueError(f"Unsupported semantic: {self.semantic}")


@dataclasses.dataclass(eq=False)
class EmbeddingAnalysis:
  """Result of model.analyze(graph) on a node embedding model.

  Usage example:

    ```python
    analysis = model.analyze(graph)
    analysis  # Interactive report in a notebook.
    print(analysis)  # Text report.
    analysis.cluster_idxs  # The cluster of each node.
    analysis.clusters  # The average of each feature in each cluster.
    analysis.separability  # How well each feature separates each cluster.
    analysis.projection  # The 2d coordinates of the projected nodes.
    analysis.features["my_feature"].distribution
    ```

  Attributes:
    target_nodeset: Name of the nodeset of the analyzed nodes.
    node_idxs: The sorted indices of the analyzed nodes in the nodeset, of shape
      [num_nodes]: all the nodes, unless the analysis was shortened by
      max_duration.
    cluster_idxs: The index of the cluster of each analyzed node, of shape
      [num_nodes]. Clusters are sorted by decreasing size.
    centroids: The center of each cluster, of shape [num_clusters, D]. The
      cluster of a node is the one with the closest centroid.
    projection: The UMAP projection of a random subset of the nodes. A table
      indexed by node index, with the columns x, y and cluster.
    centroid_projection: The UMAP projection of the centroids, of shape
      [num_clusters, 2].
    features: The distribution in the clusters of each analyzed feature, indexed
      by feature name.
    ignored_features: Semantic of the features that are not analyzed, indexed
      by feature name: only numerical, categorical and time features with a
      single value per node are analyzed, except the special features with a
      name starting with #. The semantic is UNKNOWN for a feature with a format
      unknown to DGF, and for a special feature without semantic in the schemas.
    duration_seconds: Duration of the analysis in seconds.
  """

  target_nodeset: str
  node_idxs: np.ndarray
  cluster_idxs: np.ndarray
  centroids: np.ndarray
  projection: pd.DataFrame
  centroid_projection: np.ndarray
  features: dict[str, FeatureAnalysis]
  ignored_features: dict[str, schema_lib.FeatureSemantic]
  duration_seconds: float

  @property
  def clusters(self) -> pd.DataFrame:
    """Assembles the summary of all the features in each cluster.

    Returns:
      A table with one row per cluster and a last row, named "all", for all the
      nodes. The columns are the average of each numerical feature and the
      fraction of each category (named feature=category) of each categorical
      feature.
    """
    no_feature = pd.DataFrame(index=_cluster_index(len(self.centroids)))
    return pd.concat(
        [no_feature] + [feature.summary for feature in self.features.values()],
        axis=1,
    )

  @property
  def separability(self) -> pd.DataFrame:
    """Assembles the separability of all the features for each cluster.

    Returns:
      A table with one row per cluster and one column per feature. A value
      close to 1 means that the feature tells the nodes of the cluster apart
      from the other nodes. See FeatureAnalysis.separability.
    """
    no_feature = pd.DataFrame(index=_cluster_index(len(self.centroids))[:-1])
    return pd.concat(
        [no_feature]
        + [
            feature.separability.rename(feature.name)
            for feature in self.features.values()
        ],
        axis=1,
    )

  def __repr__(self) -> str:
    from dgf.src.learning.ten_lines import embedding_analysis_report  # pylint: disable=g-import-not-at-top

    return embedding_analysis_report.text_embedding_analysis(self)

  def _repr_html_(self) -> str:
    return self.html()

  def html(self) -> str:
    """Gets the HTML representation of the analysis."""
    from dgf.src.learning.ten_lines import embedding_analysis_report  # pylint: disable=g-import-not-at-top

    return embedding_analysis_report.html_embedding_analysis(self)


def _feature_schemas(
    nodeset_name: str,
    nodeset: in_memory_graph.InMemoryNodeSet,
    model_nodeset_schema: schema_lib.NodeSchema,
    graph_nodeset_schema: schema_lib.NodeSchema | None,
) -> schema_lib.FeatureSetSchema:
  """Builds the schema of the features of a nodeset, with their semantic.

  Args:
    nodeset_name: Name of the nodeset.
    nodeset: The nodeset.
    model_nodeset_schema: Schema of the features used by the model.
    graph_nodeset_schema: Schema of other features of the nodeset, if available.

  Returns:
    The schema of each feature, from model_nodeset_schema, else from
    graph_nodeset_schema, else from the feature values. Unknown semantics are
    inferred. Features with a format unknown to DGF have no schema.
  """
  feature_schemas = {}
  for feature_name, feature_value in nodeset.features.items():
    dtype = np.asarray(feature_value).dtype.type
    if dtype in feature_format.NP_DTYPE_TO_FEATURE_FORMAT:
      feature_schemas[feature_name] = schema_lib.FeatureSchema(
          format=feature_format.NP_DTYPE_TO_FEATURE_FORMAT[dtype]
      )
  if graph_nodeset_schema is not None:
    feature_schemas |= copy.deepcopy(graph_nodeset_schema.features)
  feature_schemas |= copy.deepcopy(model_nodeset_schema.features)
  analyse_schema.infer_features_semantic(
      feature_schemas,
      container_name=f"nodeset {nodeset_name!r}",
      raise_on_error=True,
      verbose=False,
      feature_values=nodeset.features,
  )
  return feature_schemas


def _cluster_index(num_clusters: int) -> pd.Index:
  """Creates the index of a table with one row per cluster and for all nodes."""
  return pd.Index([*range(num_clusters), "all"], name="cluster")


def _numerical_distribution(
    feature_value: np.ndarray, cluster_idxs: np.ndarray, num_clusters: int
) -> pd.DataFrame:
  """Computes FeatureAnalysis.distribution for a numerical feature."""
  series = pd.Series(feature_value, dtype=np.float64)
  # The percentiles are named like the keys of PERCENTILES.
  percentiles = list(PERCENTILES.values())
  return pd.DataFrame(
      [
          series[cluster_idxs == cluster_idx].describe(percentiles=percentiles)
          for cluster_idx in range(num_clusters)
      ]
      + [series.describe(percentiles=percentiles)],
      index=_cluster_index(num_clusters),
  )


def _numerical_separability(
    feature_value: np.ndarray, cluster_idxs: np.ndarray, num_clusters: int
) -> pd.Series:
  """Computes FeatureAnalysis.separability for a numerical feature."""
  values = feature_value.astype(np.float64)
  is_valid = ~np.isnan(values)
  order = np.argsort(values[is_valid], kind="stable")
  values = values[is_valid][order]
  cluster_idxs = cluster_idxs[is_valid][order]
  # The cumulative distributions are compared after each distinct value.
  is_last_of_value = np.append(values[1:] != values[:-1], True)
  separability = np.full(num_clusters, np.nan)
  for cluster_idx in range(num_clusters):
    in_cluster = cluster_idxs == cluster_idx
    num_in_cluster = in_cluster.sum()
    num_others = len(values) - num_in_cluster
    if num_in_cluster == 0 or num_others == 0:
      # There is nothing to compare.
      continue
    cluster_cdf = np.cumsum(in_cluster)[is_last_of_value] / num_in_cluster
    others_cdf = np.cumsum(~in_cluster)[is_last_of_value] / num_others
    separability[cluster_idx] = np.abs(cluster_cdf - others_cdf).max()
  return pd.Series(separability, index=_cluster_index(num_clusters)[:-1])


def _category_name(category: np.generic) -> str:
  """Formats a categorical value for display."""
  if isinstance(category, bytes):
    return category.decode("utf-8", errors="replace") or "(empty)"
  elif isinstance(category, str):
    return category or "(empty)"
  elif isinstance(category, (float, np.floating)):
    return str(int(category)) if category.is_integer() else str(category)  # pyrefly: ignore[missing-attribute]
  elif isinstance(category, (int, np.integer, np.bool_)):
    return str(category)
  else:
    raise ValueError(f"Unsupported category type: {type(category)}")


def _distinct_names(names: list[str]) -> list[str]:
  """Makes names distinct by adding a quote to the repeated ones."""
  distinct_names = []
  for name in names:
    while name in distinct_names:
      name += "'"
    distinct_names.append(name)
  return distinct_names


def _fractions(counts: np.ndarray) -> np.ndarray:
  """Divides each row of counts by its sum. A row without count is NaN."""
  totals = counts.sum(axis=1, keepdims=True)
  return counts / np.where(totals > 0, totals, np.nan)


def _analyze_numerical_feature(
    feature_name: str,
    feature_value: np.ndarray,
    used_by_model: bool,
    cluster_idxs: np.ndarray,
    num_clusters: int,
    projected_idxs: np.ndarray,
) -> FeatureAnalysis:
  """Analyzes a numerical feature. See _analyze_feature for the arguments."""
  return FeatureAnalysis(
      name=feature_name,
      semantic=schema_lib.FeatureSemantic.NUMERICAL,
      used_by_model=used_by_model,
      distribution=_numerical_distribution(
          feature_value, cluster_idxs, num_clusters
      ),
      separability=_numerical_separability(
          feature_value, cluster_idxs, num_clusters
      ),
      projected_values=feature_value[projected_idxs],
  )


def _analyze_categorical_feature(
    feature_name: str,
    feature_value: np.ndarray,
    used_by_model: bool,
    cluster_idxs: np.ndarray,
    num_clusters: int,
    projected_idxs: np.ndarray,
) -> FeatureAnalysis:
  """Analyzes a categorical feature. See _analyze_feature for the arguments.

  Only the _MAX_NUM_CATEGORIES most frequent categories are kept: the other
  ones are grouped in a last category.
  """
  is_missing = (
      np.isnan(feature_value)
      if feature_value.dtype.kind == "f"
      else np.zeros(len(feature_value), dtype=bool)
  )
  categories, codes = np.unique(feature_value[~is_missing], return_inverse=True)
  group_names = []
  if len(categories) > _MAX_NUM_CATEGORIES:
    # There are too many categories: the least frequent ones are grouped.
    kept = np.sort(
        np.argsort(-np.bincount(codes), kind="stable")[:_MAX_NUM_CATEGORIES]
    )
    new_codes = np.full(len(categories), _MAX_NUM_CATEGORIES)
    new_codes[kept] = np.arange(_MAX_NUM_CATEGORIES)
    categories, codes = categories[kept], new_codes[codes]
    group_names = ["(other)"]
  names = _distinct_names(
      [_category_name(category) for category in categories] + group_names
  )

  counts = np.bincount(
      cluster_idxs[~is_missing] * len(names) + codes,
      minlength=num_clusters * len(names),
  ).reshape(num_clusters, len(names))
  total_counts = counts.sum(axis=0, keepdims=True)
  other_counts = total_counts - counts
  separability = 0.5 * np.abs(
      _fractions(counts) - _fractions(other_counts)
  ).sum(axis=1)
  # There is nothing to compare if the cluster or the other nodes have no value.
  has_values = (counts.sum(axis=1) > 0) & (other_counts.sum(axis=1) > 0)
  node_names = np.full(len(feature_value), None, dtype=object)
  node_names[~is_missing] = np.array(names, dtype=object)[codes]
  return FeatureAnalysis(
      name=feature_name,
      semantic=schema_lib.FeatureSemantic.CATEGORICAL,
      used_by_model=used_by_model,
      distribution=pd.DataFrame(
          _fractions(np.concatenate([counts, total_counts])),
          index=_cluster_index(num_clusters),
          columns=names,
      ),
      separability=pd.Series(
          np.where(has_values, separability, np.nan),
          index=_cluster_index(num_clusters)[:-1],
      ),
      projected_values=node_names[projected_idxs],
  )


def _analyze_feature(
    feature_name: str,
    semantic: schema_lib.FeatureSemantic,
    feature_value: np.ndarray,
    used_by_model: bool,
    cluster_idxs: np.ndarray,
    num_clusters: int,
    projected_idxs: np.ndarray,
) -> FeatureAnalysis | None:
  """Computes the distribution of a feature in each cluster.

  Args:
    feature_name: Name of the feature.
    semantic: Semantic of the feature.
    feature_value: Value of the feature for each analyzed node, of shape [N,
      ...].
    used_by_model: Whether the feature is an input of the model.
    cluster_idxs: Cluster of each analyzed node, of shape [N].
    num_clusters: Number of clusters.
    projected_idxs: Indices of the projected nodes among the analyzed nodes.

  Returns:
    The analysis of the feature, or None if the feature is not analyzed, see
    EmbeddingAnalysis.ignored_features.
  """
  if feature_value.ndim == 2 and feature_value.shape[1] == 1:
    # A feature with a single value per node can be stored with shape [N, 1].
    feature_value = feature_value[:, 0]
  if feature_name.startswith("#") or feature_value.ndim != 1:
    # Special features and features with several values per node are ignored.
    return None
  if semantic in (
      schema_lib.FeatureSemantic.NUMERICAL,
      schema_lib.FeatureSemantic.TIMESTAMP,
      schema_lib.FeatureSemantic.TIMEDELTA,
  ):
    return _analyze_numerical_feature(
        feature_name,
        feature_value,
        used_by_model,
        cluster_idxs,
        num_clusters,
        projected_idxs,
    )
  elif semantic == schema_lib.FeatureSemantic.CATEGORICAL:
    return _analyze_categorical_feature(
        feature_name,
        feature_value,
        used_by_model,
        cluster_idxs,
        num_clusters,
        projected_idxs,
    )
  elif semantic in (
      schema_lib.FeatureSemantic.EMBEDDING,
      schema_lib.FeatureSemantic.TIMESERIES,
      schema_lib.FeatureSemantic.PRIMARY_ID,
      schema_lib.FeatureSemantic.MASK,
      schema_lib.FeatureSemantic.TEXT,
  ):
    # The values of these features are not numbers or categories.
    return None
  else:
    raise ValueError(
        f"Unsupported semantic of feature {feature_name!r}: {semantic}"
    )


def analyze_embeddings(
    embeddings: np.ndarray,
    node_idxs: np.ndarray,
    nodeset_name: str,
    nodeset: in_memory_graph.InMemoryNodeSet,
    model_nodeset_schema: schema_lib.NodeSchema,
    graph_nodeset_schema: schema_lib.NodeSchema | None,
    num_clusters: int,
    num_projected_nodes: int,
    start_time: float,
    random_seed: int,
    verbose: int,
) -> EmbeddingAnalysis:
  """Clusters and projects node embeddings, and describes each cluster.

  See NodeEmbeddingModel.analyze for details.

  Args:
    embeddings: The embedding of each analyzed node, of shape [N, D].
    node_idxs: The sorted indices in nodeset of the analyzed nodes, of shape
      [N].
    nodeset_name: Name of nodeset.
    nodeset: The nodeset of the embedded nodes.
    model_nodeset_schema: Schema of the features of nodeset used by the model.
    graph_nodeset_schema: Schema of nodeset in the graph, to interpret the
      features that are not used by the model. If None, they are interpreted
      with infer_schema_semantic.
    num_clusters: The number of clusters.
    num_projected_nodes: Maximum number of nodes in the projection.
    start_time: Time at which the analysis started, with the computation of the
      embeddings, in seconds since the epoch.
    random_seed: Seed of the clustering, projection, and selection of the
      projected nodes.
    verbose: Verbosity level (1+ prints logs).

  Returns:
    The analysis.
  """
  num_nodes = len(embeddings)
  if num_clusters < 1 or num_clusters > num_nodes:
    raise ValueError(
        "num_clusters must be between 1 and the number of analyzed nodes"
        f" ({num_nodes}). Got {num_clusters}."
    )
  if num_projected_nodes < 1:
    raise ValueError(
        f"num_projected_nodes must be positive. Got {num_projected_nodes}."
    )
  if not np.isfinite(embeddings).all():
    raise ValueError(
        "The embeddings contain NaN or infinite values. The model is likely"
        " broken."
    )
  rng = np.random.default_rng(random_seed)
  projected_idxs = np.sort(
      rng.choice(
          num_nodes, size=min(num_projected_nodes, num_nodes), replace=False
      )
  )

  if verbose >= 1:
    log.info("Clustering %d embeddings in %d clusters", num_nodes, num_clusters)
  # The centroids are computed on a subset of the nodes.
  kmeans_idxs = rng.choice(
      num_nodes, size=min(_MAX_NUM_KMEANS_NODES, num_nodes), replace=False
  )
  centroids = embedding_lib.kmeans(
      embeddings[kmeans_idxs], num_clusters, random_seed
  )
  cluster_idxs = embedding_lib.closest_centroid(embeddings, centroids)
  # Clusters are sorted by decreasing size.
  order = np.argsort(
      -np.bincount(cluster_idxs, minlength=num_clusters), kind="stable"
  )
  cluster_idxs = np.argsort(order)[cluster_idxs]
  centroids = centroids[order]

  if verbose >= 1:
    log.info("Projecting %d embeddings in 2 dimensions", len(projected_idxs))
  # The centroids are projected with the nodes.
  projected_points = embedding_lib.umap(
      np.concatenate([embeddings[projected_idxs], centroids]),
      random_seed=random_seed,
  )

  if verbose >= 1:
    log.info("Computing the distribution of the features in the clusters")
  feature_schemas = _feature_schemas(
      nodeset_name, nodeset, model_nodeset_schema, graph_nodeset_schema
  )
  features = {}
  # The features with a format unknown to DGF have no schema.
  ignored_features = {
      feature_name: schema_lib.FeatureSemantic.UNKNOWN
      for feature_name in nodeset.features
      if feature_name not in feature_schemas
  }
  for feature_name, feature_schema in feature_schemas.items():
    if feature_name not in nodeset.features:
      raise ValueError(
          f"The feature {feature_name!r} of the schema of nodeset"
          f" {nodeset_name!r} is not in the graph. Available features:"
          f" {sorted(nodeset.features)}."
      )
    feature = _analyze_feature(
        feature_name,
        feature_schema.semantic,
        np.asarray(nodeset.features[feature_name])[node_idxs],
        used_by_model=feature_name in model_nodeset_schema.features,
        cluster_idxs=cluster_idxs,
        num_clusters=num_clusters,
        projected_idxs=projected_idxs,
    )
    if feature is None:
      ignored_features[feature_name] = feature_schema.semantic
    else:
      features[feature_name] = feature

  return EmbeddingAnalysis(
      target_nodeset=nodeset_name,
      node_idxs=node_idxs,
      cluster_idxs=cluster_idxs,
      centroids=centroids,
      projection=pd.DataFrame(
          {
              "x": projected_points[: len(projected_idxs), 0],
              "y": projected_points[: len(projected_idxs), 1],
              "cluster": cluster_idxs[projected_idxs],
          },
          index=pd.Index(node_idxs[projected_idxs], name="node_idx"),
      ),
      centroid_projection=projected_points[len(projected_idxs) :],
      features=features,
      ignored_features=ignored_features,
      duration_seconds=time.time() - start_time,
  )
