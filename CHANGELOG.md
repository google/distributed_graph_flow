# Changelog

## 0.2.0

### Features

- Add macOS (Apple Silicon / `arm64`, macOS 12+) pip wheels for `dgf` and `dgf-nightly`.
- Add `dgf-nightly` package published daily to PyPI.
- Add `dgf.learning.train_node_embedding_model` and `NodeEmbeddingModel` (GraphMAE self-supervised node embeddings).
- Add the `random_seed` argument to `train_node_model`, `train_link_model` and
  `train_node_embedding_model`.
- Add the `mode` argument of `dgf.learning.train_node_embedding_model` to select the self-supervised algorithm (`"MAE"` or `"DAE"`) and its hyper-parameters (`dgf.learning.NodeEmbeddingMAEHParam`, `dgf.learning.NodeEmbeddingDAEHParam`).
- Add `model.analyze()` to node embedding models: an interactive report that
  clusters the embeddings, plots them with UMAP and describes the clusters.
- Train `dgf.learning.train_node_embedding_model` on the snapshots of a graph
  (`dgf.data.GraphSnapshots`), with a few snapshots in memory at a time. Slice
  `GraphSnapshots` without reading their graphs (e.g. `snapshots[:-10]`), and
  read only some of their features with the `schema_filter` argument of
  `dgf.io.read_graph_snapshots`. Snapshots in memory are reused across multiple
  batches and replaced asynchronously from a prefetch buffer, which makes the
  training faster.
- Add GraphSAGE and GCN architectures (`architecture="graphsage"` and `architecture="gcn"`).
- Add `model.analyze()` for feature importance and structural sensitivity analysis.
- Add `dgf.sampling.BigQueryGraphSampler` and `dgf.sampling.create_bigquery_view_from_spanner` for BigQuery and Spanner Graph sampling.
- Add `dgf.transform.canonicalize_graph` and `dgf.transform.perturb`.
- Add `dgf.util.split_train_valid` and `dgf.util.split_train_valid_temporal` to split data into training and validation sets.
- Add TensorFlow Hub, TensorFlow Text, and Keras Hub text embedding normalizers.
- Speed up in-memory subgraph sampling, feature gathering, and GATv2 backward pass.

## 0.0.4

### Features

- Speed-up in-process graph neighbor sampler by ~4x.
- Add support for Graph Transformer layers `dgf.jax.layers.HeterogeneousGraphTransformerConfig`. Enable them in the high-level API with `architecture="heterogeneous_graph_transformer",`.
- Show the model architecture in the `model.describe()` widget.
- Make the TG-GNN dependency optional (weak dependency).
- Speed-up semi-distributed graph neighbor sampler.
