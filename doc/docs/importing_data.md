# Importing Data

Graph Flow (GF) offers several ways to import your data, depending on its
original format and size. This guide describes the supported paths to import
graph data.

From the simplest to the most advanced, the options are:

1.  **Generate a GF in-memory graph** directly in Python. This option is suited
    for **small graphs** (i.e., graphs that fit in the memory of a single
    machine, up to ~1 billion edges) that are not already in a supported
    format, and for generating small synthetic datasets.
2.  **Generate on-disk GF graph files** using Python, C++, Go, Apache Beam,
    SQL, etc. This option is suited for importing or generating **large
    graphs** in the [GF graph format](file_formats.md). The format is simple
    (two JSON files and a set of tabular files), so it can be written manually
    or with the GF utility functions available in Python (in-process and Apache
    Beam).
3.  **Import data from a supported external format** such as Graph AI HGraph,
    TF-GNN graph samples, Spanner Graph, BigQuery Graph, NetworkX, or Sparse
    Deferred. This option is suited for migration and integration setups.

## Generate a GF in-memory graph

Generating a graph in memory means creating two objects:

-   `dgf.data.GraphSchema`: The definition of the graph structure (the list of
    nodesets, edgesets, and features).
-   `dgf.data.InMemoryGraph`: The graph data, a dataclass containing NumPy
    arrays.

See the [In-memory graph tutorial](tutorial/in_memory_graph.ipynb) for details.

For example, the following code creates a graph with a nodeset `client` and an
edgeset `transaction` connecting clients to clients (the same graph is used in
the on-disk section below):

```python
import dgf
import numpy as np

schema = dgf.data.GraphSchema(
    node_sets={
        "client": dgf.data.NodeSchema(
            features={
                "#id": dgf.data.FeatureSchema(
                    format=dgf.data.FeatureFormat.BYTES,
                    semantic=dgf.data.FeatureSemantic.PRIMARY_ID,
                ),
                "age": dgf.data.FeatureSchema(
                    format=dgf.data.FeatureFormat.INTEGER_64,
                    semantic=dgf.data.FeatureSemantic.NUMERICAL,
                ),
            }
        ),
    },
    edge_sets={
        "transaction": dgf.data.EdgeSchema(
            source="client",
            target="client",
            features={
                "amount": dgf.data.FeatureSchema(
                    format=dgf.data.FeatureFormat.FLOAT_32,
                    semantic=dgf.data.FeatureSemantic.NUMERICAL,
                ),
            },
        ),
    },
)

graph = dgf.data.InMemoryGraph(
    node_sets={
        "client": dgf.data.InMemoryNodeSet(
            num_nodes=3,
            features={
                "#id": np.array([b"c1", b"c2", b"c3"]),
                "age": np.array([34, 27, 51], dtype=np.int64),
            },
        ),
    },
    edge_sets={
        "transaction": dgf.data.InMemoryEdgeSet(
            # Row 0: source node indices. Row 1: target node indices.
            adjacency=np.array([[0, 1, 0], [1, 2, 2]], dtype=np.int64),
            features={
                "amount": np.array([12.5, 100.0, 7.2], dtype=np.float32),
            },
        ),
    },
)

dgf.validate.validate_graph(graph, schema)
dgf.io.write_graph(graph, schema, "/tmp/my_graph")
```

Remarks:

-   In memory, the edge `adjacency` is an integer array of shape
    `[2, num_edges]` containing the **indices** of the source and target nodes
    (their positions in the nodeset arrays), not their primary keys. The primary
    keys are used in the on-disk format.
-   Feature arrays have shape `[num_nodes or num_edges, <feature shape>]`.
-   If you generate a graph manually, check that the graph is valid with
    `dgf.validate.validate_graph(graph, schema)`.

## Generate on-disk graph files

A GF on-disk graph is a directory that contains:

-   `schema.json`: The graph schema (a serialized `dgf.data.GraphSchema`).
-   `metadata.json`: The container type used to store the data (Parquet or
    TFRecord) and metadata.
-   For each nodeset and edgeset, a sharded file containing, as a table, the
    primary key, the features, and (for edgesets) the adjacency of that
    nodeset or edgeset.

The full specification is available in
[Graph File Format](file_formats.md#directory-structure).

For example, consider a graph with a nodeset `client` and an edgeset
`transaction` connecting clients to clients. The tables might look like:

**Nodeset `client`** (e.g., `nodesets/client@*.parquet`)

| `#id` | `age` | `country` |
| :--- | :--- | :--- |
| `"c1"` | 34 | `"CH"` |
| `"c2"` | 27 | `"FR"` |
| `"c3"` | 51 | `"US"` |

**Edgeset `transaction`** (e.g., `edgesets/transaction@*.parquet`)

| `#source` | `#target` | `amount` | `timestamp` |
| :--- | :--- | :--- | :--- |
| `"c1"` | `"c2"` | 12.50 | 1759996800 |
| `"c2"` | `"c3"` | 100.00 | 1760000400 |
| `"c1"` | `"c3"` | 7.20 | 1760004000 |

Remarks:

-   The nodeset primary key column (here `#id`) has the `PRIMARY_ID` semantic in
    the schema. Its type is bytes or int32/int64.
-   `#id` is not a reserved name; it is only a convention. The primary key of a
    nodeset can have any name: it is the feature defined with the `PRIMARY_ID`
    semantic in the schema.
-   The `#source` and `#target` columns of an edgeset reference the primary keys
    of the source and target nodesets. An edgeset can optionally have its own
    primary key column (also defined with the `PRIMARY_ID` semantic).
-   Those tables mirror the NumPy arrays of `dgf.data.InMemoryGraph`.

The corresponding `schema.json` is:

```json
{
  "node_sets": {
    "client": {
      "features": {
        "#id": {"format": "BYTES", "semantic": "PRIMARY_ID"},
        "age": {"format": "INTEGER_64", "semantic": "NUMERICAL"},
        "country": {"format": "BYTES", "semantic": "CATEGORICAL"}
      }
    }
  },
  "edge_sets": {
    "transaction": {
      "source": "client",
      "target": "client",
      "features": {
        "amount": {"format": "FLOAT_32", "semantic": "NUMERICAL"},
        "timestamp": {"format": "INTEGER_64", "semantic": "TIMESTAMP"}
      }
    }
  }
}
```

Remarks:

-   `source` and `target` are the names of the source and target nodesets. The
    `#source` and `#target` adjacency columns are implicit and are not listed in
    the edgeset features.
-   Only `format` is required for each feature. The possible formats are
    `INTEGER_32`, `INTEGER_64`, `FLOAT_32`, `FLOAT_64`, `BYTES`, and `BOOL`. The
    possible semantics are `NUMERICAL`, `CATEGORICAL`, `EMBEDDING`, `TIMESTAMP`,
    `TIMEDELTA`, `TIMESERIES`, `PRIMARY_ID`, `MASK`, and `UNKNOWN` (default).
-   Other optional fields include `shape` (e.g., `[16]` for a 16-dimensional
    embedding; `null`, `[]`, or `[1]` for a scalar), `num_categorical_values`,
    `is_timeseries`, `is_creation_time`, and `group`. See
    `dgf.data.FeatureSchema` for details. `dgf.io.write_graph` writes all fields
    explicitly.

The corresponding `metadata.json` is:

```json
{
  "version": 0,
  "container": "PARQUET"
}
```

### Choosing a container

-   **Parquet** (recommended, default): Efficient, open-source, and compatible
    with many tools and cloud services (notably Google Cloud Spanner and
    BigQuery, e.g., with `EXPORT DATA ... format = 'PARQUET'`).
-   **TFRecord + `tf.train.Example`**: Supported for TensorFlow and TF-GNN
    interoperability, though Parquet is generally faster and preferred.

### Writing utilities

The format can be written manually, or with GF utility functions:

-   `dgf.io.write_graph`: Writes an in-memory graph from Python.
-   `dgf.beam.io.write_graph`: Writes a distributed graph from Apache Beam in
    Python.

If you generate a graph manually, validate it with `dgf.io.read_graph` followed
by `dgf.validate.validate_graph`, or with the `dgf-validate-graph` CLI.

## Import data from a supported external format

GF can read the following external formats directly. Combine an in-process
reader with `dgf.io.write_graph` (or a Beam reader with
`dgf.beam.io.write_graph`) to convert the data into a GF graph.

| Format | In-process (small graphs) | Apache Beam (large graphs) |
| :--- | :--- | :--- |
| [Graph AI HGraph](file_formats.md#graph-ai-hgraph) | `dgf.io.read_graphai_hgraph` | `dgf.beam.io.read_graphai_hgraph` |
| [TF Graph Samples](file_formats.md#tf-graph-samples) | `dgf.io.read_tfgnn_graphs` | `dgf.beam.io.read_tfgnn_graphs` |
| Spanner Graph | `dgf.io.read_spanner_graph` | `dgf.beam.io.read_spanner_graph` |
| BigQuery Graph | `dgf.io.read_bigquery_graph` | `dgf.beam.io.read_bigquery_graph` |
| NetworkX | `dgf.convert.networkx_to_graph` | - |
| Sparse Deferred struct | `dgf.convert.sparse_deferred_struct_to_graph` | - |

Remarks:

-   `dgf.io.export_bigquery_graph_to_disk` exports a BigQuery Graph directly
    into a GF graph directory without loading it in memory, making it efficient
    for large graphs.
-   Popular public datasets can be fetched directly as GF graphs, e.g., with
    `dgf.io.fetch_ogb_graph`, `dgf.io.fetch_relbench_graph`,
    `dgf.io.fetch_graphland_graph`, `dgf.io.fetch_jena_climate_graph`, or
    `dgf.io.fetch_traffic_graph`.
