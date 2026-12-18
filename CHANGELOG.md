# Changelog

## New release

### Features

- Read several Graph Snapshots datasets with the same schema as a single one
  with the `multi` argument of `dgf.io.read_graph_snapshots`, e.g. to train a
  model on the snapshots of several graphs.
- Embed numerical features with learned periodic embeddings (PBLD) by default in
  `train_node_model`, `train_link_model`, and `train_node_embedding_model`.
  Disable with `pbld=False`.
- Speed up the training on TF Graph Samples: The samples of a batch are parsed
  and merged in C++, and the batches are normalized and sent to the device with
  less overhead. Add `dgf.io.read_merged_tfgnn_graphs` to read TF Graph Samples
  as merged batches.
- Compute the `embedding_rank_ratio` and `target_rank_ratio` metrics of
  `train_node_embedding_model` without SVD, which makes the training faster.
  The effective rank is now the participation ratio of the eigenvalues of the
  covariance matrix: The values differ from the previous entropy-based ones.
- Make the TensorFlow functions and SavedModels exported from the models
  faster: The input is padded for `batch_size` graph samples (new argument of
  `to_tensorflow_function` and `to_tensorflow_saved_model`, 1 by default)
  instead of a full training batch. The padding is capped at the one from the
  training data. Set `batch_size=None` to use the padding from the training
  data. A model without a sampling plan always uses the padding from the
  training data. The `SERIALIZED_TFGNN_GRAPHS` input format runs the graph
  samples one at a time and only accepts `batch_size=1` or `None`.

## 0.3.0

### Features

- Add `mode` argument to `dgf.learning.train_node_embedding_model` to select
  the self-supervised algorithm (`"MAE"` or `"DAE"`) and its hyper-parameters
  (`dgf.learning.NodeEmbeddingMAEHParam`,
  `dgf.learning.NodeEmbeddingDAEHParam`).
- Add `model.analyze()` to node embedding models: an interactive report that
  clusters the embeddings, plots them with UMAP, and describes the clusters.
- Train `dgf.learning.train_node_embedding_model` on the snapshots of a graph
  (`dgf.data.GraphSnapshots`), with a few snapshots in memory at a time. Slice
  `GraphSnapshots` without reading their graphs (e.g., `snapshots[:-10]`), and
  read only selected features with the `schema_filter` argument of
  `dgf.io.read_graph_snapshots`. Snapshots in memory are reused across multiple
  batches and replaced asynchronously from a prefetch buffer, which makes the
  training faster. Add `dgf.io.write_graph_snapshots` with resumable writing.
- Add `FeatureSemantic.TEXT`, automatic text detection, and
  `dgf.transform.TextEmbeddingNormalizer` across `train_node_model`,
  `train_link_model`, and `model.describe()`.
- Add `dgf.sampling.TemporalStrategy` (`LAST` and `AUTO`) and use `AUTO` by
  default in the Simple API trainers.
- Improve default architectures, schedules, and leakage safety for
  `train_node_model` and `train_link_model`.
- Add `dgf.jax.layers.MessageAggregation.MEAN_STD_COUNT`,
  `dgf.jax.layers.Sequential` / `SequentialConfig`, residual MLP helpers, and
  structural node degree features.
- Add `dgf.transform.BoolNormalizer`, `dgf.transform.OneHotNormalizer`,
  `dgf.transform.ImputeNanNormalizer`, and `dgf.transform.conform_graph`.
- Add `random_seed` argument to `train_node_model`, `train_link_model`, and
  `train_node_embedding_model`.
- Add `dgf.util.split_train_valid` and `dgf.util.split_train_valid_temporal`
  to split data into training and validation sets.
- Add direct TensorFlow SavedModel export method and composite-key support in
  Spanner Graph samplers.
- Add `dgf.io.fetch_relbench_graph` and parallel nodeset/edgeset graph writing.
- Speed up `LinkPredictionModel` inference with batched C++ subgraph merging
  and pre-normalized features.
- Migrate public documentation to GitHub Pages
  (https://google.github.io/distributed_graph_flow/).

## 0.2.0

### Features

- Add macOS (Apple Silicon / `arm64`, macOS 12+) pip wheels for `dgf` and `dgf-nightly`.
- Add `dgf-nightly` package published daily to PyPI.
- Add `dgf.learning.train_node_embedding_model` and `NodeEmbeddingModel` (GraphMAE self-supervised node embeddings).
- Add GraphSAGE and GCN architectures (`architecture="graphsage"` and `architecture="gcn"`).
- Add `model.analyze()` for feature importance and structural sensitivity analysis.
- Add `dgf.sampling.BigQueryGraphSampler` and `dgf.sampling.create_bigquery_view_from_spanner` for BigQuery and Spanner Graph sampling.
- Add `dgf.transform.canonicalize_graph` and `dgf.transform.perturb`.
- Add TensorFlow Hub, TensorFlow Text, and Keras Hub text embedding normalizers.
- Speed up in-memory subgraph sampling, feature gathering, and GATv2 backward pass.

## 0.0.4

### Features

- Speed-up in-process graph neighbor sampler by ~4x.
- Add support for Graph Transformer layers `dgf.jax.layers.HeterogeneousGraphTransformerConfig`. Enable them in the high-level API with `architecture="heterogeneous_graph_transformer",`.
- Show the model architecture in the `model.describe()` widget.
- Make the TG-GNN dependency optional (weak dependency).
- Speed-up semi-distributed graph neighbor sampler.
