# Experiments

[Back to the project README](../README.md) | [Full experimental report](../docs/experiments.md)

This directory preserves the development process, including initial learning exercises, training logs and benchmarking tools. It is separate from the application and the automated regression suite in `tests/`.

| Path | Contents |
|---|---|
| `learning/` | Small PyTorch and reinforcement learning exercises used to develop understanding of tensors, gradients, neural networks, discounted returns and TD targets |
| `profiling/profile_training.py` | Controlled timing and cProfile workload for the current training pipeline |
| `compare_checkpoints.py` | Final nine-agent comparison on piece seeds 50-69 |
| `logs/baselines/` | Random, heuristic and untrained neural-agent results |
| `logs/v1/`, `logs/v2/` | Early learning results and intermediate training checkpoints' performance |
| `logs/v3/` | DQN-style training stability configurations |
| `logs/v4/` | Line reward, score reward and potential-based shaping experiments |
| `logs/v5/` | Raw and normalized extended-feature experiments |
| `logs/benchmarks/` | Final comparison of selected saved models |

Run commands from the repository root using the configured Python environment:

```bash
python -m experiments.learning.torch_basics
python -m experiments.profiling.profile_training --profile
python -m experiments.compare_checkpoints
```

The learning scripts are educational examples rather than dependencies of the application. The comparison and profiling commands load published weights from the central agent registry and do not overwrite them. New training runs use `train.py`; choose a separate output directory and keep new logs with their associated configuration.

The [experimental report](../docs/experiments.md) distinguishes training performance, checkpoint-selection evaluation and the final evaluation results. The historical logs are retained as evidence, including unsuccessful runs.
