# JAX-Based Graph Neural Networks

Low-level Flax Linen GNN layers and training utilities operating on
`dgf.data.JaxInMemoryGraph`.

- `flax_train.py`: Training loop (`train`) and JIT step builders
  (`build_train_step`, `build_valid_step`).
- `metric_writer.py`: TensorFlow-optional scalar metric writers.
- `common.py`: Shared layer protocols, activation lookup, and precision
  constants.
- `layers/`: Feature embedding (`preprocess.py`), MLP blocks (`standard.py`),
  heterogeneous message passing (`hetero_gnn.py`, `graph_attention.py`,
  `message_passing_ops.py`), timeseries encoders (`timeseries_cnn.py`,
  `timeseries_transformer.py`), self-supervised learning (`graphmae.py`,
  `graphdae.py`, `graph_masking.py`), and prediction heads
  (`classification.py`, `regression.py`).
