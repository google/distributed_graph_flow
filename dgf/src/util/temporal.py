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

"""Temporal utilities for timeseries schema metadata extraction."""

import collections
import dataclasses

from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import schema as schema_lib
import numpy as np


@dataclasses.dataclass(frozen=True)
class TimeseriesGroupSpec:
  """Pre-resolved metadata grouping features that share the same timestamp feature.

  Attributes:
    timestamp_feature_name: Name of the associated timestamp feature. None for
      un-timestamped timeseries.
    feature_names: List of feature names associated with this timestamp.
  """

  timestamp_feature_name: str | None
  feature_names: list[str]


@dataclasses.dataclass(frozen=True)
class TimeseriesSchemaCache:
  """Pre-resolved schema metadata for fast timeseries filtering."""

  node_sets: dict[str, list[TimeseriesGroupSpec]]
  edge_sets: dict[str, list[TimeseriesGroupSpec]]
  has_timeseries: bool


def creation_time_feature_name(
    schemas: schema_lib.FeatureSetSchema,
) -> str | None:
  """Infers the feature name for entity creation time."""
  ts_features = []
  for feat_name, feat in schemas.items():
    if feat.is_creation_time and not feat.is_timeseries and feat.group is None:
      if feat.format != schema_lib.FeatureFormat.INTEGER_64:
        raise ValueError(
            f"Creation time feature '{feat_name}' must"
            f" have format INTEGER_64. Got {feat.format}."
        )
      ts_features.append(feat_name)
  if len(ts_features) > 1:
    raise ValueError(
        "Multiple creation time features found:"
        f" {ts_features}. Please only provide one."
    )
  return ts_features[0] if ts_features else None


def edgeset_creation_time_feature_name(
    es_schema: schema_lib.EdgeSchema,
    schema: schema_lib.GraphSchema,
) -> str | None:
  """Infers creation timestamp feature for an edgeset, falling back to connected node creation times."""
  feat_name = creation_time_feature_name(es_schema.features)
  if feat_name is not None:
    return feat_name

  if es_schema.source in schema.node_sets:
    src_ts = creation_time_feature_name(
        schema.node_sets[es_schema.source].features
    )
    if src_ts in es_schema.features:
      return src_ts

  if es_schema.target in schema.node_sets:
    tgt_ts = creation_time_feature_name(
        schema.node_sets[es_schema.target].features
    )
    if tgt_ts in es_schema.features:
      return tgt_ts

  return None


def group_creation_time_feature_name(
    group_name: str, schemas: schema_lib.FeatureSetSchema
) -> str | None:
  """Infers the creation time sequence feature name for a group."""
  for name, sch in schemas.items():
    if sch.is_creation_time and sch.is_timeseries:
      sch_group = sch.group or name
      if sch_group == group_name:
        return name
  return None


def nodeset_timestamp_features(
    schema: schema_lib.GraphSchema,
) -> dict[str, str]:
  """Infers nodeset creation timestamp feature names from schema."""
  result = {}
  for name, ns in schema.node_sets.items():
    ts = creation_time_feature_name(ns.features)
    if ts is not None:
      result[name] = ts
  return result


def edgeset_timestamp_features(
    schema: schema_lib.GraphSchema,
) -> dict[str, str]:
  """Infers edgeset creation timestamp feature names from schema."""
  result = {}
  for name, es in schema.edge_sets.items():
    ts = edgeset_creation_time_feature_name(es, schema)
    if ts is not None:
      result[name] = ts
  return result


def edgeset_has_node_creation_time(
    schema: schema_lib.GraphSchema, edgeset_name: str
) -> bool:
  """Tests if either endpoint nodeset of an edgeset has a creation time."""
  edgeset_schema = schema.edge_sets[edgeset_name]
  return any(
      creation_time_feature_name(schema.node_sets[nodeset_name].features)
      is not None
      for nodeset_name in (edgeset_schema.source, edgeset_schema.target)
  )


def _extract_entity_set_timeseries_specs(
    features: dict[str, schema_lib.FeatureSchema],
) -> list[TimeseriesGroupSpec]:
  """Extracts and groups timeseries feature specs for a node set or edge set."""
  grouped_features: dict[str, list[str]] = collections.defaultdict(list)
  ungrouped_features: list[str] = []

  for fname, fschema in features.items():
    if not fschema.is_timeseries:
      continue
    grp = fschema.group or (fname if fschema.is_creation_time else None)
    if grp is not None:
      grouped_features[grp].append(fname)
    else:
      ungrouped_features.append(fname)

  specs = []
  for grp_name, fnames in grouped_features.items():
    ts_feat_name = group_creation_time_feature_name(grp_name, features)
    specs.append(
        TimeseriesGroupSpec(
            timestamp_feature_name=ts_feat_name, feature_names=fnames
        )
    )

  if ungrouped_features:
    specs.append(
        TimeseriesGroupSpec(
            timestamp_feature_name=None, feature_names=ungrouped_features
        )
    )

  return specs


def get_mask_feature_name(
    feature_name: str, schemas: schema_lib.FeatureSetSchema
) -> str | None:
  """Gets the authoritative mask feature name associated with a given feature.

  A mask feature has `semantic=FeatureSemantic.MASK` and explicitly shares the
  same `group` as the feature being masked.

  Args:
    feature_name: Name of the feature to find the mask for.
    schemas: The feature set schema (`Dict[str, FeatureSchema]`).

  Returns:
    The name of the mask feature if found, or None if the feature has no
    associated sequence group or mask in the schema.
  """
  feature_schema = schemas[feature_name]
  ts_group = feature_schema.group
  if ts_group is None:
    return None
  for name, sch in schemas.items():
    if (
        sch.semantic == schema_lib.FeatureSemantic.MASK
        and sch.group == ts_group
    ):
      return name
  return None


def extract_timeseries_schema_cache(
    schema: schema_lib.GraphSchema,
) -> TimeseriesSchemaCache:
  """Extracts and pre-resolves timeseries feature metadata from a schema."""
  node_sets_cache: dict[str, list[TimeseriesGroupSpec]] = {}
  for ns_name, ns_schema in schema.node_sets.items():
    node_sets_cache[ns_name] = _extract_entity_set_timeseries_specs(
        ns_schema.features
    )

  edge_sets_cache: dict[str, list[TimeseriesGroupSpec]] = {}
  for es_name, es_schema in schema.edge_sets.items():
    edge_sets_cache[es_name] = _extract_entity_set_timeseries_specs(
        es_schema.features
    )

  has_ts = any(node_sets_cache.values()) or any(edge_sets_cache.values())
  return TimeseriesSchemaCache(
      node_sets=node_sets_cache,
      edge_sets=edge_sets_cache,
      has_timeseries=has_ts,
  )


def schema_has_timeseries_features(schema: schema_lib.GraphSchema) -> bool:
  """Returns True if any feature in the schema is a timeseries feature."""
  for ns_schema in schema.node_sets.values():
    for f_schema in ns_schema.features.values():
      if f_schema.is_timeseries:
        return True
  for es_schema in schema.edge_sets.values():
    for f_schema in es_schema.features.values():
      if f_schema.is_timeseries:
        return True
  return False


def schema_has_dynamic_timeseries_features(
    schema: schema_lib.GraphSchema,
) -> bool:
  """Returns True if any feature in the schema is a timeseries feature with dynamic shape."""
  for ns_schema in schema.node_sets.values():
    for f_schema in ns_schema.features.values():
      if f_schema.is_timeseries and not f_schema.is_static_shape():
        return True
  for es_schema in schema.edge_sets.values():
    for f_schema in es_schema.features.values():
      if f_schema.is_timeseries and not f_schema.is_static_shape():
        return True
  return False


def get_timeseries_step_shape(
    fschema: schema_lib.FeatureSchema,
) -> tuple[int | None, ...]:
  """Returns per-step feature dimension, excluding leading sequence length shape[0]."""
  if not fschema.is_timeseries:
    raise ValueError("Feature schema must be a timeseries feature.")
  elif fschema.shape is None or not fschema.shape:
    raise ValueError(
        "Timeseries feature schema must have at least 1 dimension (sequence"
        f" length at shape[0]), but got shape={fschema.shape}."
    )
  return fschema.shape[1:]


def with_sequence_length(
    fschema: schema_lib.FeatureSchema,
    seq_len: int,
) -> schema_lib.FeatureSchema:
  """Returns a copy of the schema with shape[0] set to seq_len."""
  step_shape = get_timeseries_step_shape(fschema)
  return dataclasses.replace(
      fschema,
      shape=(seq_len,) + step_shape,
      is_timeseries=True,
  )


def expand_mask_dims(mask: np.ndarray, target: np.ndarray) -> np.ndarray:
  """Expands `mask` dimensions to match `target.ndim` for broadcasting.

  Usage example:
  ```python
    mask_for_where = dgf.src.util.temporal.expand_mask_dims(mask, raw_val)
    result = np.where(mask_for_where, raw_val, fill_value)
  ```

  Args:
    mask: Input boolean mask array.
    target: Target array whose number of dimensions `mask` should match.

  Returns:
    The expanded `mask` array with trailing singleton dimensions added if
    `mask.ndim < target.ndim`, or the original `mask` otherwise.
  """
  if mask.ndim < target.ndim:
    return np.expand_dims(mask, axis=tuple(range(mask.ndim, target.ndim)))
  return mask


def expand_batch_seed_timestamps(
    sample: in_memory_graph_lib.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    schema: schema_lib.GraphSchema,
    seed_timestamps: np.ndarray,
) -> dict[str, np.ndarray]:
  """Expands 1D batch seed timestamps across all node and edge sets in a merged graph.

  Args:
    sample: The merged `InMemoryGraph` batch sample.
    merge_offsets: Mapping from node set name to node offset array [0, o_1, ...,
      o_J, (sentinel)].
    schema: The graph schema.
    seed_timestamps: 1D array of shape (J,) containing the seed timestamp for
      each subgraph in the batch.

  Returns:
    A dictionary mapping each entity name (node set and edge set) to an array of
    seed timestamps matching that entity's length in `sample`.
  """
  assert seed_timestamps.ndim == 1
  num_subgraphs = len(seed_timestamps)
  result: dict[str, np.ndarray] = {}

  for node_set_name in schema.node_sets:
    offsets = merge_offsets[node_set_name]
    assert len(offsets) >= num_subgraphs + 1
    counts = np.diff(offsets[: num_subgraphs + 1])
    subgraph_ids = np.repeat(np.arange(num_subgraphs), counts)
    total_nodes = sample.node_sets[node_set_name].num_nodes
    # In padded graphs, total_nodes includes padding/sentinel dummy nodes at the
    # end. We assign them index 0 (giving them seed_timestamps[0]) so
    # downstream transforms receive valid values before padding masks are
    # applied.
    if total_nodes is not None and (d := total_nodes - len(subgraph_ids)) > 0:
      subgraph_ids = np.pad(subgraph_ids, (0, d), constant_values=0)
    result[node_set_name] = seed_timestamps[subgraph_ids]

  for edge_set_name, edge_set_schema in schema.edge_sets.items():
    src_nodeset = edge_set_schema.source
    edge_set = sample.edge_sets[edge_set_name]
    src_indices = edge_set.adjacency[0]
    result[edge_set_name] = result[src_nodeset][src_indices]

  return result
