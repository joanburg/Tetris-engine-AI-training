# Technical architecture

[Back to the project README](../README.md) | [Experimental results](experiments.md)

## 1. Design overview

The project separates the game rules from decision-making, learning, evaluation and rendering. The same custom engine is used by all three types of agents, so their policies can be compared under identical game rules and piece sequences.

```mermaid
flowchart TD
    E[TetrisEngine] --> A[Legal placements and simulated afterstates]
    A --> F[Feature extraction]
    F --> N[AfterstateNetwork]
    N --> P[Choose a legal placement]
    P --> E
    E --> T[Transition collection]
    T --> R[Replay buffer]
    R --> B[Batch optimization]
    B --> N
    B --> Q[Target network synchronization]
    Q --> B
```

The diagram describes the neural training pipeline. The heuristic and random agents use the same engine but do not require a trained network. The graphical viewer and benchmark runner are consumers of the agents rather than parts of the training algorithm.

## 2. Game engine

The engine is implemented in [`game/`](../game/).

| Module | Responsibility |
|---|---|
| `board.py` | Grid storage, collision checking, placement, hard drops and line clearing |
| `pieces.py` | Tetromino definitions, unique rotations and seeded 7-bag generation |
| `engine.py` | Game state, scoring, legal actions, non-destructive simulations and game-over detection |

A standard board contains 20 rows and 10 columns. Its NumPy `uint8` grid stores zero for an empty cell and values 1-7 for the seven piece types. Nonzero cells are treated as occupied; the piece identifiers also allow the renderer to display different colors.

Rotations are generated once and deduplicated. A shuffled bag contains one of each of the seven tetrominoes; a new bag is generated when the previous one is exhausted. An explicit seed makes the piece sequence reproducible.

### Actions and scoring

A decision is a pair `(rotation, column)`. The engine checks whether the rotated shape can be placed at the top of the board, calculates its hard-drop position and applies the placement. It clears complete rows, updates the game statistics, draws the next piece and determines whether another legal placement exists.

| Lines cleared by one placement | Score gained |
|---:|---:|
| 0 | 0 |
| 1 | 100 |
| 2 | 300 |
| 3 | 500 |
| 4 | 800 |

This simplified action model is deliberately different from a real-time Tetris game. There are no frame-by-frame movement decisions, wall kicks, hold mechanics or sliding a piece under an overhang. Game over occurs when the current piece has no legal placement from the top of the board.

### Afterstates

`simulate_action()` applies a hypothetical placement to a copy of the board, including line clearing, without modifying the live board or consuming another piece. It returns a `PlacementResult` containing the resulting board, lines cleared and landing row. `get_afterstates()` performs this simulation for every legal action.

An afterstate represents the deterministic outcome of a chosen action before the next random piece is incorporated into the decision state. It lets an agent compare the consequences of its available actions directly, rather than learning which keyboard input to issue.

## 3. Feature representation

The feature pipeline is implemented in [`environment/features.py`](../environment/features.py). Features are computed from the resulting board after placement and line clearing, together with the number of lines cleared by that placement.

Let $h_i$ denote the height of column $i$, and let $H$ and $W$ denote the board dimensions. The height of an empty column is zero.

| Index | Feature | Definition |
|---:|---|---|
| 0 | Aggregate height | Sum of all column heights, $\sum_i h_i$ |
| 1 | Holes | Empty cells below an occupied cell in their column; aggregate height minus occupied cell count |
| 2 | Bumpiness | Sum of absolute adjacent height differences, $\sum_i \lvert h_{i+1}-h_i\rvert$ |
| 3 | Lines cleared | Number of complete rows removed by the simulated placement |
| 4 | Maximum height | Largest column height |
| 5 | Well depth | Sum of positive differences between a column's height and the lower of its two neighboring heights; the outer walls are treated as having height $H$ |
| 6 | Hole depth | Sum, over empty cells, of the number of occupied cells above each one in its column |

The well-depth feature is a simplified surface measure, not a count of all possible enclosed wells.

The supported representations are:

| Feature set | Inputs | Scaling |
|---|---:|---|
| `basic` | 4 | Raw features 0-3 |
| `extended` | 7 | All raw features |
| `extended_normalized` | 7 | All features divided by fixed, board-size-dependent scales |

For the standard 20 x 10 board, the normalization divisors in feature order are `[200, 200, 180, 4, 20, 200, 1000]`. These are fixed theoretical bounds or conservative scales, not statistics fitted to training data.

`get_action_candidates()` returns an `ActionCandidates` object with an ordered tuple of actions, a matching `float32` feature matrix of shape `(N, D)`, and the feature-set name. For a terminal state, the matrix has shape `(0, D)`.

The compressed representation reduces the size of the learning problem, but is lossy: distinct boards can have identical feature vectors. It also omits information such as the remaining contents of the piece bag. The model is therefore an approximate action-value estimator, not an exact value function over the complete Markov state.

## 4. Agents and neural network

The agents in [`agents/`](../agents/) expose `choose_action(engine)` for evaluation.

- **Random:** uniformly samples a legal placement using its own random-number generator.
- **Heuristic:** scores each candidate using a fixed linear combination of basic features. The default score is $-0.5h-1.0o-0.3b+2.0l$, where $h,o,b,l$ are aggregate height, holes, bumpiness and lines cleared.
- **Neural:** predicts a scalar action value for each candidate and chooses the largest value during greedy play. During training it can instead sample a random legal action with probability $\epsilon$.

[`AfterstateNetwork`](../models/networks.py) is a small multilayer perceptron:

```text
D input features -> Linear(D, 64) -> ReLU
                 -> Linear(64, 64) -> ReLU
                 -> Linear(64, 1) -> scalar
```

The basic network has 4,545 trainable parameters; the seven-input version has 4,737. The final layer is linear and has no output activation. For a batch of candidates, the output is a one-dimensional vector of predicted returns.

Writing $x(s,a)$ for the features of the simulated outcome of action $a$ in state $s$, the greedy policy is

$$
a^*=\arg\max_{a\in A(s)} f_\theta(x(s,a)).
$$

The prediction includes the return from the current placement under the learning target below. It is not necessary to add its immediate reward again when selecting an action.

## 5. Reinforcement learning

[`train.py`](../train.py) drives the interaction loop. The principal learning functions live in [`training/trainer.py`](../training/trainer.py), with experience storage in [`training/replay_buffer.py`](../training/replay_buffer.py).

Each transition stores:

- `features`: the selected placement's feature vector.
- `reward`: the immediate training reward.
- `next_features`: all legal candidates for the newly reached decision state.
- `terminated`: whether the game has ended.

The replay buffer is a bounded deque. Random minibatches of past transitions reduce dependence on consecutive experiences and permit off-policy learning from exploratory actions. The online model supplies current predictions. A separate frozen target model is synchronized periodically to make the bootstrapped targets less volatile.

### Bellman targets

For an ordinary DQN-style update, the target for a transition with next decision state $s'$ is

$$
y=\begin{cases}
r & \text{if terminal},\\
r+\gamma\max_{a'\in A(s')} f_{\bar\theta}(x(s',a')) & \text{otherwise}.
\end{cases}
$$

Here $\theta$ denotes online-network parameters and $\bar\theta$ denotes target-network parameters. The implementation uses a DQN-style Bellman update on afterstate features instead of a conventional network with one output per discrete action.

Double DQN separates the choice of the next action from its evaluation:

$$
a'^*=\arg\max_{a'\in A(s')} f_\theta(x(s',a')),
\qquad y=r+\gamma f_{\bar\theta}(x(s',a'^*)).
$$

Terminal targets remain equal to the immediate reward. The target computation is detached from gradients. Adam minimizes either mean squared error or Huber loss between online predictions and targets. Optional global gradient-norm clipping limits the magnitude of the gradients before the optimizer step.

### Reward functions

[`environment/rewards.py`](../environment/rewards.py) supports two base rewards:

| Mode | Reward |
|---|---|
| `lines` | Number of lines cleared by the placement |
| `score` | Game-score increase divided by 100 |

The score reward is nonlinear in the number of lines cleared: clearing four at once yields reward 8 rather than 4. Game scoring itself is independent of the selected training reward.

Optional potential-based shaping adds a dense term to the base reward:

$$
\Phi(s)=-0.05h-0.10o-0.03b,
\qquad r'=r+\gamma\Phi(s')-\Phi(s).
$$

The potential uses raw features of the board before and after the action, with zero potential at game over. For a complete episode starting at an empty board, the discounted shaping terms telescope to zero. This property is tested in [`test_shaping.py`](../tests/test_shaping.py). The usual optimal-policy invariance result for potential-based shaping assumes a suitable full-state formulation; it does not guarantee unchanged learned policies with this compressed feature representation and approximate optimization.

### Default training settings

| Setting | Value |
|---|---|
| Episodes | 200 |
| Maximum pieces per episode | 1,000 |
| Discount factor | 0.99 |
| Adam learning rate | 0.001 |
| Replay capacity | 10,000 |
| Replay warm-up | 256 transitions |
| Minibatch size | 64 |
| Optimization frequency | Every 4 environment steps after warm-up |
| Target synchronization | Every 100 optimization updates |
| Exploration | 1.0 initially, multiplied by 0.98 per episode, minimum 0.05 |
| Network initialization seed | 42 |
| Training piece seeds | 1000 + zero-based episode index |
| Exploration / replay seeds | 123 / 456 |
| Checkpoint evaluation | Greedy play on seeds 0-4, initially and every 10 episodes by default |

A game-over transition is terminal. A training episode stopped only by the 1,000-piece limit is a truncation and its last transition still bootstraps. The initial weights can remain the best saved checkpoint if no later evaluation improves upon them.

The trainer saves best-by-lines (with score as tiebreaker), best-by-score (with lines as tiebreaker) and final model weights in a generated output directory. It does not save optimizer or replay state for resuming a run. Published models are described in [the checkpoint guide](../checkpoints/README.md).

## 6. Performance engineering

Four changes reduce redundant work:

1. Hard-drop landing rows are calculated from distances to obstacles rather than testing every intermediate row.
2. Cached action candidates are passed between successive decisions and transition collection, avoiding repeated simulation of the same state.
3. Board features are extracted for all candidate boards in a NumPy batch.
4. Variable-length sets of next candidates are concatenated for network inference, then split back into groups for individual Bellman targets.

The unoptimized basic-feature transition collector and individual target calculations remain useful as correctness references. Regression tests compare the optimized results with simpler implementations. The current [profiling script](../experiments/profiling/profile_training.py) measures a controlled 512-step workload without modifying published checkpoints.

## 7. Alternative Gymnasium interface

[`TetrisEnv`](../environment/tetris_env.py) wraps the same engine in the Gymnasium API. It is retained for future experiments and is **not used by the current custom trainer, benchmark or graphical viewer**.

Its default action space is `Discrete(40)`, encoding an action as `rotation * cols + column`. The observation contains a binary board and the current piece index (0-6). `info["action_mask"]` identifies legal actions. In-range but illegal placements receive a reward of -1 without advancing the engine, while valid placements receive the number of lines cleared. Every attempted in-range action advances the environment step counter. Termination and the configurable step-limit truncation are reported separately.

For example:

```python
from environment.tetris_env import TetrisEnv

env = TetrisEnv()
try:
    observation, info = env.reset(seed=42)
    action = env.action_space.sample(mask=info["action_mask"])
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

The adapter provides a starting point for conventional discrete-action RL libraries. Such integrations are not implemented here; some algorithms require additional work to respect legal-action masks or process dictionary observations. The [Gymnasium test](../tests/test_tetris_env.py) runs the environment checker and verifies a legal placement.

## 8. Evaluation, visualization and correctness

[`evaluation/benchmark.py`](../evaluation/benchmark.py) evaluates agents on a sequence of seeded games, stopping at game over or a specified piece limit. [`play.py`](../play.py) is the configurable headless entry point. [`visualization/watch.py`](../visualization/watch.py) uses the same agent interface to show live play with adjustable speed and pause/restart controls. Neither updates the neural model.

The shared [agent registry](../agents/loader.py) maps showcase names to checkpoint files and their feature representations. The 21-test suite covers board operations, piece rotations, optimized hard drops, candidate reuse, rewards, shaping, replay storage, target calculations, checkpoint serialization, extended feature configurations and the Gymnasium adapter. Run it from the repository root with `python -m pytest -q`.
