# Graph File Format

This document presents the various on-disk file formats supported by GF. For the
in-memory graph formats, read [this doc instead](graph_formats.md).

## GF Graph

The GF Graph format is the primary and most efficient way to serialize small and
large graphs. The format is efficient, compatible with open-source / cloud,
suited for distributed reading & writing, and easy to create manually or with
other tools.

### Usage

Reading and writing a GF Graph in memory is done respectively with
`dgf.io.read_graph` and `dgf.io.write_graph`.

```python
graph, schema = dgf.io.read_graph("/path/to/ogb_arxiv")

dgf.io.write_graph(graph, schema, path="/tmp/my_graph_parquet")

# Write a graph using TF_RECORD container. By default, DGF uses Parquet files.
dgf.io.write_graph(
    graph, schema, path="/tmp/my_graph_tfrecord", container="TF_RECORD")
```

Reading and writing a GF Graph as a Beam distributed graph is done respectively
with `dgf.beam.io.read_graph` and `dgf.beam.io.write_graph`.

### Directory structure

A GF graph is structured as follows:

-   `metadata.json`: A JSON specifying details about the graph encoding:
    -   `version`: Version of the format as an integer.
    -   `container`: Container format used to store node and edge data:
        `"PARQUET"` (default) or `"TF_RECORD"`.
    -   `timestamp`: Optional integer creation timestamp.
    -   Optionally, contains the number of nodes and edges in each
        nodesets/edgesets.
-   `schema.json`: The `dgf.data.GraphSchema` graph schema in JSON.
    -   The nodesets are required to have a feature of type bytes or
        int (int32, int64) with semantic `PRIMARY_KEY`.
    -   The edgesets can optionally have a feature of type bytes or
        int (int32, int64) with semantic `PRIMARY_KEY`. This specifies if the
        edges have ids.
-   `nodesets` directory:
    -   `<nodeset name>@*.<ext>`: Feature values for each nodeset stored as
        sharded files (`.parquet` for `PARQUET` or `.tfrecord.gz` for
        `TF_RECORD`). The primary key column (e.g., `#id`) specifies the ID of
        the node.
-   `edgesets` directory:
    -   `<edgeset name>@*.<ext>`: Source and target node ID, and feature
        values, of each edgeset, stored as sharded files (`.parquet` for
        `PARQUET` or `.tfrecord.gz` for `TF_RECORD`). The optional `#id` column
        specifies the ID of the edge. The ID of the source and target nodes are
        stored in the `#source` and `#target` features.

### Supported Containers

GF Graph supports the following container formats:

#### Parquet (`PARQUET`)

Parquet has become the de facto format for tabular data. It provides efficient
columnar storage and compression. Many internal and external tools can produce
parquet files natively (e.g., `EXPORT DATA` in Google SQL / BigQuery with
`format = 'PARQUET'`, or Beam pipelines). You can use `parquet-tools` to
inspect parquet files directly.

Files are stored with the `.parquet` extension.

#### TFRecord (`TF_RECORD`)

TFRecord containers store serialized `tf.train.Example` protos compressed with
GZIP (`.tfrecord.gz` extension). Each record corresponds to a node or an edge.
This format is well-suited for integration with TensorFlow and TF-GNN pipelines.

## GF Graph Snapshots

The GF Graph Snapshots format organizes multiple independent
[GF Graphs](#gf-graph) into a single dataset directory, where each snapshot
captures the state of the same graph at a distinct point in time. All snapshots
share a single graph schema and are ordered chronologically by their integer
timestamp, making this format well-suited for evolving graphs and for building
temporal graphs.

### Usage

Reading a GF Graph Snapshots dataset into memory is done with
`dgf.io.read_graph_snapshots` (which returns a `dgf.data.GraphSnapshots` object
sorted by increasing timestamp) or
`dgf.io.read_graph_snapshots_as_temporal_graph` (which reads the snapshots and
combines them into a single temporal graph via
`dgf.transform.combine_graph_snapshots`). Validating the dataset layout and
checking all snapshot graphs against the shared schema is done with
`dgf.validate.validate_snapshots`.

```python
# Validate the dataset layout and check all snapshot graphs against schema.json.
dgf.validate.validate_snapshots("/tmp/my_snapshots")

# Read the snapshots as a chronologically ordered sequence of graphs.
snapshots = dgf.io.read_graph_snapshots("/tmp/my_snapshots")

# Or read and combine them directly into a single temporal graph.
temporal_graph, temporal_schema = dgf.io.read_graph_snapshots_as_temporal_graph(
    "/tmp/my_snapshots"
)

# Read several datasets with the same schema (/tmp/my_datasets/a and
# /tmp/my_datasets/b) as a single one, e.g. to train a model on all of them.
snapshots = dgf.io.read_graph_snapshots("/tmp/my_datasets", multi=["a", "b"])
```

A GF Graph Snapshots dataset can be created manually (for example, by exporting
each snapshot into `snapshots/<snapshot_id>/` and writing the root
`metadata.json` and `schema.json`) or written from Python using the standard GF
IO functions:

```python
import dataclasses

dgf.io.write_snapshot_metadata(
    dgf.data.GraphSnapshotsMetadata(
        format=dgf.data.GraphSnapshotsFormat.GRAPH_SNAPSHOTS,
        version=0,
    ),
    "/tmp/my_snapshots/metadata.json",
)
dgf.io.write_schema(schema, "/tmp/my_snapshots/schema.json")

for snapshot_id, (timestamp, graph) in snapshots_by_id.items():
  dgf.io.write_graph(
      dataclasses.replace(graph, timestamp=timestamp),
      schema,
      path=f"/tmp/my_snapshots/snapshots/{snapshot_id}",
  )
```

### Directory structure

A GF Graph Snapshots dataset is structured as follows:

-   `metadata.json`: A JSON (`dgf.data.GraphSnapshotsMetadata`) marking the root
    directory as a snapshots dataset, e.g. `{"format": "graph_snapshots",
    "version": 0}`:
    -   `format`: Must be `"graph_snapshots"`
        (`dgf.data.GraphSnapshotsFormat.GRAPH_SNAPSHOTS`).
    -   `version`: Version of the format as an integer (currently `0`).
-   `schema.json`: The `dgf.data.GraphSchema` shared by all snapshots in JSON
    (must not already contain timeseries features when combining with
    `dgf.transform.combine_graph_snapshots`).
-   `snapshots` directory:
    -   `<snapshot id>/`: One subdirectory per snapshot, structured as a
        standard [GF Graph](#gf-graph) (`metadata.json`, `nodesets/`,
        `edgesets/`, and optional `schema.json`), with the following additional
        requirements:
        -   Each snapshot's `metadata.json` **must** define an integer
            `timestamp`.
        -   Timestamps must be **unique** across all snapshots in the dataset.
        -   The `<snapshot id>` directory names can be arbitrary; snapshots are
            ordered strictly by the `timestamp` in their `metadata.json`, not by
            directory name.
        -   When reading via `dgf.io.read_graph_snapshots`, the root
            `schema.json` overrides any per-snapshot `schema.json` (having a
            per-snapshot `schema.json`, as written by `dgf.io.write_graph`, is
            optional and allows reading individual snapshots standalone with
            `dgf.io.read_graph`).

## Graph AI HGraph

A Graph AI HGraph (or just HGraph) is another directory-based format for
defining heterogeneous graphs.

The HGraph format is similar to the GF format, with two major differences:

-   Nodes and edges are stored as `tf.train.Example` or other proprietary
    protos (instead of parquet files).
-   The protos are encapsulated within SSTables, RecordIO or TF Records.
-   The schema is defined by a TF-GNN schema proto (instead of a GF JSON
    Schema). This schema is more lenient (e.g., ID features are optional) and
    does not carry semantic information.

**Recommendation**

For efficiency reasons (up to 100x speed difference), Cloud / open-source
compatibility, and ease of creation / consumption, using the GF format is always
recommended over the Graph AI HGraph format.

### Usage

Reading and writing a Graph AI HGraph in memory is done respectively with
`dgf.io.read_graphai_hgraph` and `dgf.io.write_graphai_hgraph`.

Reading and writing a Graph AI HGraph as a Beam distributed graph is done respectively
with `dgf.beam.io.read_graphai_hgraph` and `dgf.beam.io.write_graphai_hgraph`.

Combining `dgf.io.read_graphai_hgraph` with `dgf.io.write_graph` allows you to
convert small (e.g. <100 edges) HGraph into GF graphs.

The
"convert_hgraph_to_gf_graph" example 
Beam CLI allows you to convert large HGraph to GF Graph.

## TF Graph Samples

A TF Graph Samples file defines one or several small heterogeneous graphs, where
each graph fits into memory of a single computer. TF Graph Samples files are well
suited to represent a large amount of small graphs e.g., graph samples.

A TF Graph Samples file (or sharded file) is a TensorFlow Record file containing
serialized `tensorflow.Example` protos, following the conventions of TF GNN
Graph.

Note: Unlike for Graph AI HGraph, the use of `tf.train.Example` in TF Graph
Samples is mostly efficient.

### Usage

TF Graph Samples can be read/written in memory using `dgf.io.read_tfgnn_graphs` and
`dgf.io.write_tfgnn_graphs`.

TF Graph Samples can be read/written in Beam using
`dgf.beam.io.read_tfgnn_graphs` and `dgf.beam.io.write_tfgnn_graphs`.

## IO Benchmark

IO operations are benchmarked using the
[IO benchmark](https://github.com/google/distributed_graph_flow/blob/main/benchmark/in_process_io_main.py).
GF Graph with Parquet is **~10x faster** to load than TF-based formats:

```text
=================================================================================================================================
Wall time (s)      CPU time (s)       Wall time (s)/unit    units/s            Name
=================================================================================================================================
        0.17107            0.27005            0.00000       989889.30224    Read DGF Graph from local (PARQUET); num_nodes=169343 num_edges=1166243 (169343)
        1.54088            4.04064            0.00001       109900.37120    Read GraphAI Graph from local; num_nodes=169343 num_edges=1166243 (169343)
=================================================================================================================================
```
