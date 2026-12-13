# Saved model checkpoints

[Back to the project README](../README.md) | [Experiment details](../docs/experiments.md)

The repository preserves 34 model weight files: 11 registered showcase models and 23 archived checkpoints. These are small PyTorch `state_dict` files, not complete serialized agents or resumable training sessions. The network architecture and feature representation must match the saved weights.

## Showcase models

The authoritative mapping is [`agents/loader.py`](../agents/loader.py). All files in the table are under `showcase/`.

| Agent name | Checkpoint file | Feature set | Purpose |
|---|---|---|---|
| `huber` | `v3_huber_200ep_best.pth` | basic | Default showcase; strong score and survival |
| `original` | `v3_original_200ep_best.pth` | basic | Highest average score in the final comparison |
| `double` | `v3_double_200ep_best.pth` | basic | Double DQN best-lines checkpoint |
| `double-final` | `v3_double_200ep_final.pth` | basic | Double DQN final checkpoint |
| `v4-lines-best` | `v4_huber_lines_200ep_best.pth` | basic | V4 line-reward best-lines checkpoint |
| `v4-lines-score` | `v4_huber_lines_200ep_best_score.pth` | basic | V4 line-reward best-score checkpoint |
| `v4-lines-final` | `v4_huber_lines_200ep_final.pth` | basic | V4 line-reward final checkpoint |
| `v4-shaped` | `v4_huber_lines_shaped_200ep_best.pth` | basic | Potential-based reward shaping |
| `v4-score` | `v4_huber_score_200ep_best.pth` | basic | Score-based training reward |
| `v5-raw` | `v5_huber_lines_extended_200ep_best.pth` | extended | Weak seven-feature raw-input policy |
| `v5-norm` | `v5_huber_lines_extended_normalized_200ep_best.pth` | extended_normalized | Weak normalized seven-feature policy |

A model named `best` was selected according to its average lines, with score used as a tiebreaker, on the checkpoint-selection evaluation seeds. The `best_score` suffix reverses that priority. A `final` checkpoint contains the model at the end of training. The `200ep` component denotes the configured training length, not necessarily the episode at which the best checkpoint was saved. See the [experiment report](../docs/experiments.md) for the corresponding best-episode numbers.

The `random` and `heuristic` agents require no checkpoint. The weaker neural models are intentionally available so that different learned behaviours can be compared visually.

From the repository root:

```bash
python -m visualization.watch --agent huber
python -m visualization.watch --agent v5-raw
python -m play --agent original --episodes 20 --seed 50
```

## Archive

`archive/legacy/` contains early checkpoints that are not registered for normal use. `archive/v1/` through `archive/v5/` hold other historical snapshots, including intermediate and final models. The early V1 file was overwritten during development; the archive should not be interpreted as containing every original model state ever evaluated.

Archived checkpoints have not all been subjected to the final benchmark. They are retained for historical comparison rather than recommended as the default policies.

## Loading a new or archived checkpoint

For published agents, use `load_agent(name)`. To evaluate a newly trained model, supply the matching feature set explicitly:

```python
from pathlib import Path

import torch

from agents.neural_agent import NeuralAgent
from environment.features import FEATURE_COUNTS
from evaluation.benchmark import evaluate_agent
from models.networks import AfterstateNetwork

feature_set = "basic"
path = Path("runs/huber/v5_huber_lines_basic_200ep_best.pth")

model = AfterstateNetwork(input_dim=FEATURE_COUNTS[feature_set])
model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
model.eval()
agent = NeuralAgent(model, seed=789, feature_set=feature_set)

print(evaluate_agent(agent, seeds=range(50, 70), max_pieces=1000))
```

This example assumes the 200-episode Huber training command has already been run with `--output-dir runs/huber`. Use `extended` or `extended_normalized` only for checkpoints trained using that exact representation. Matching the input dimension alone is insufficient to distinguish the two seven-input feature sets.

Only load checkpoints from sources you trust. Use `weights_only=True` and CPU mapping as the shared loader does.

## New training outputs

The training script writes its new weights to `runs/` by default, or to a user-selected `--output-dir`. It refuses to write inside `checkpoints/` or overwrite existing output checkpoint files with the same names. The default runs directory is ignored by Git.

To intentionally publish a new showcase model, copy the selected weights into `showcase/` and add a name, filename and correct feature set to the agent registry. Training outputs are not automatically registered or committed.
