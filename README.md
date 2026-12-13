
# Tetris AI — Deep Reinforcement Learning

A Tetris-playing AI built from scratch using Python, NumPy and PyTorch.

This project explores how a neural network can learn to play Tetris
through reinforcement learning, using a custom game engine and an
afterstate-based action evaluation architecture.

The project was developed as a hands-on exploration of machine learning,
from basic tensor operations and gradient descent to deep reinforcement
learning, experimental evaluation and performance optimization.

## Highlights

- Custom Tetris engine with collision detection, rotations, line
  clearing and seeded 7-bag piece generation.
- Random and heuristic agents for baseline comparisons.
- Afterstate-based deep reinforcement learning.
- Experience replay, target networks and epsilon-greedy exploration.
- Experiments with Double DQN, Huber loss, gradient clipping,
  reward shaping and feature normalization.
- Interactive Pygame visualization.
- 11 pretrained neural agents, including unsuccessful experimental models.
- 21 automated tests.

## Results

Agents were evaluated over 20 games using identical piece-generation
seeds (50–69), with a maximum of 1,000 pieces per game.

| Agent | Average score | Average lines | Survival rate |
|---|---:|---:|---:|
| V3 Original | 51,665 | 361.00 | 80% |
| V3 Huber | 51,560 | 387.85 | 95% |
| V4 Lines (final) | 49,465 | 375.95 | 85% |
| V4 Lines (best score) | 47,860 | 350.90 | 85% |
| Heuristic | 42,430 | 388.05 | 90% |
| V4 Shaped | 41,425 | 376.00 | 90% |
| V4 Score | 31,400 | 257.45 | 50% |
| V5 Normalized | 2,700 | 26.35 | 0% |
| V5 Extended | 0 | 0.00 | 0% |

The V3 Original agent achieved the highest average score,
approximately 21.8% higher than the heuristic baseline.

The V3 Huber agent achieved a similar score while surviving
19 out of 20 evaluation games, making it the default showcase agent.

Survival refers to reaching the evaluation limit without a game over,
rather than playing indefinitely.

Not all experimental modifications improved performance.
In particular, extending the feature representation resulted in
substantially weaker agents under the tested training configurations.

Full results are available in the
[benchmark log](experiments/logs/benchmarks/final_comparison.txt).

## Gameplay demonstration

Here are showcased 2 agents playing the game. One of them is the best performing model, trained with Huber loss configuration.
The other agent performs very badly, it was trained with more board features without normalising, and it resulted in a failed experiment.
![Huber agent playing Tetris](docs/media/huber_best.gif)

![Failed training agent playing Tetris](docs/media/raw_v5.gif)

## Installation

The project was developed and tested using Python 3.13 on Windows.

Clone the repository:

```bash
git clone https://github.com/joanburg/Tetris-engine-AI-training.git
cd Tetris-engine-AI-training
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Pretrained models are included in the repository.
No training or GPU is required to watch the AI play.

## Watch the AI play

Launch the graphical viewer:

```bash
python -m visualization.watch --agent huber
```

Try other agents:

```bash
python -m visualization.watch --agent heuristic
python -m visualization.watch --agent original
python -m visualization.watch --agent random
python -m visualization.watch --agent v5-raw
python -m visualization.watch --agent v5-norm
```

Available controls:

| Key | Action |
|---|---|
| Space | Pause or resume |
| Up arrow | Increase speed |
| Down arrow | Decrease speed |
| R | Restart game |
| Escape | Exit |

Use `--seed` to select the piece-generation seed.

## How it works

Instead of directly predicting keyboard inputs, the neural agent
evaluates possible placements of the current tetromino.

For every decision:

1. Enumerate legal rotations and column positions.
2. Simulate the resulting board for every placement.
3. Extract numerical features from each resulting board.
4. Predict the expected discounted return using the neural network.
5. Select the highest-valued placement.

The basic feature representation contains:

- Aggregate column height.
- Number of holes.
- Board bumpiness.
- Lines cleared by the placement.

The basic neural network uses two hidden layers of 64 neurons,
ReLU activations and a scalar output.

```text
Legal placements
       |
       v
Simulated afterstates
       |
       v
Feature extraction
       |
       v
Neural network (4 -> 64 -> 64 -> 1)
       |
       v
Select highest-valued placement
```

During training, the network learns from stored experiences
using temporal-difference targets and a separate target network.

## Headless evaluation

Evaluate an agent without opening the graphical interface:

```bash
python -m play --agent huber --episodes 20 --seed 50
```

Run the complete final comparison:

```bash
python -m experiments.compare_checkpoints
```

Use `--help` to display the available arguments and agents.

## Training

Train a new model from scratch:

```bash
python -m train --experiment huber --episodes 200 --output-dir runs/huber
```

Available training configurations:

| Argument | Options |
|---|---|
| `--experiment` | original, double, huber, clipping, combined |
| `--reward` | lines, score |
| `--features` | basic, extended, extended_normalized |
| `--shaping` | Enable potential-based reward shaping |
| `--episodes` | Number of training episodes |
| `--eval-interval` | Evaluation frequency |
| `--output-dir` | Checkpoint output directory |

Training produces checkpoints for the best line-clearing performance,
the best scoring performance and the final network.

Generated checkpoints are kept separate from published models
to prevent accidental overwriting.

## Repository structure

```text
agents/          Random, heuristic and neural agents
checkpoints/     Showcase and historical model weights
environment/     Features, rewards and Gymnasium adapter
evaluation/      Agent benchmarking
experiments/     Learning exercises, profiling and experimental logs
game/            Core Tetris engine
models/          Neural network architecture
tests/           Automated tests
training/        Replay buffer and reinforcement learning algorithms
visualization/   Pygame renderer and graphical viewer

play.py          Headless evaluation entry point
train.py         Training entry point
```

The Gymnasium adapter is included as an alternative interface for
future reinforcement learning experiments. The current training
pipeline interacts directly with the custom Tetris engine.

## Development

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the automated tests:

```bash
python -m pytest -q
```

Check code quality:

```bash
python -m ruff check .
python -m ruff format --check .
```

Profile the training pipeline:

```bash
python -m experiments.profiling.profile_training --profile
```
## Further documentation

- [Technical architecture](docs/architecture.md)
- [Experiments and results](docs/experiments.md)
- [Saved model checkpoints](checkpoints/README.md)
- [Experiment directory guide](experiments/README.md)

## Limitations and future work

- The engine uses simplified hard-drop placement actions rather
  than real-time Tetris movement.
- The neural network uses handcrafted board features.
- Training can be unstable and is sensitive to hyperparameters.
- Experimental results are based on limited training runs.
- Evaluation games have a fixed maximum length.

Possible extensions include alternative feature representations,
convolutional neural networks, additional reinforcement learning
algorithms, multi-seed training experiments and GPU acceleration.
