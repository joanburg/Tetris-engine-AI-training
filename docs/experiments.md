# Experiments and results

[Back to the project README](../README.md) | [Technical architecture](architecture.md) | [Saved models](../checkpoints/README.md)

## 1. Objective and evaluation protocol

The project explores whether a small neural network can learn useful Tetris placement strategies from experience and improve upon a hand-designed heuristic. The experiments also investigate training stability, rewards, feature representations and execution speed. This is an exploratory engineering project rather than a statistically exhaustive benchmark study.

Three types of evidence are kept separate:

- **Training:** performance of an exploratory epsilon-greedy policy and its optimization loss.
- **Checkpoint selection:** greedy evaluation during training, using seeds 0-4 with a 1,000-piece cap for the V3-V5 experiments.
- **Final comparison:** greedy play on 20 different piece-generation seeds (50-69), with the same cap, for a selected set of saved models and the heuristic baseline.

Score, lines cleared and pieces placed are all relevant: a policy can prioritize survival or clear multiple lines at once to earn higher scores. Survival rate is the fraction of games that do not end in game over before or at the evaluation limit. It is not a measurement of indefinite survival. The reported standard deviation is the population standard deviation of scores across evaluation games. Score per line is the ratio of average score to average lines, not an average of per-game ratios; the benchmark reports zero when no lines were cleared.

## 2. Initial baselines and early learning (V1-V2)

The early experiments established baselines before training the neural network. These archived results used different sample sizes and should not be treated as the final held-out comparison.

| Agent / checkpoint | Games | Average score | Average lines | Average pieces |
|---|---:|---:|---:|---:|
| Random | 100 | 8 | 0.08 | 25.94 |
| Heuristic | 5 | 43,060 | 393.60 | 1,000.00 |
| Untrained neural network | 5 | 2,320 | 22.60 | 97.80 |
| V1 trained | 5 | 760 | 7.60 | 59.00 |
| V2, episode 100 | 5 | 1,200 | 11.40 | 58.20 |
| V2, episode 150 | 5 | 42,180 | 346.40 | 878.00 |
| V2, episode 200 | 5 | 2,000 | 16.20 | 82.60 |

Sources: [baseline logs](../experiments/logs/baselines/), [V1 result](../experiments/logs/v1/result_trained_agent_v1.txt) and [V2 results](../experiments/logs/v2/result_trained_agents_v2.txt).

The initial V1 result was weaker than the untrained model. V2 demonstrated that a network could learn to survive much longer, but its performance later collapsed. The episode-150 checkpoint reached the 1,000-piece limit in four of its five recorded games, whereas the episode-200 checkpoint performed poorly.

This motivated periodic greedy evaluation and preservation of the best model rather than relying exclusively on final weights or training loss. The V1 archive contains a historically overwritten checkpoint, so the recorded V1 result should not be treated as a guarantee that the exact original weights are still available.

## 3. V3: training stability

Five 200-episode configurations were compared using the four basic features and line-clearing reward:

| Configuration | Target calculation | Loss | Gradient clipping |
|---|---|---|---|
| Original | Ordinary DQN-style | MSE | None |
| Double | Double DQN | MSE | None |
| Huber | Ordinary DQN-style | Huber | None |
| Clipping | Ordinary DQN-style | MSE | Global norm 1.0 |
| Combined | Double DQN | Huber | Global norm 1.0 |

The table below reports the best line-clearing checkpoint (using score as the tiebreaker) and the final greedy evaluation on the five checkpoint-selection seeds. Episode 0 represents evaluation before training.

| Configuration | Best episode | Best average lines | Score at best-lines checkpoint | Final average lines | Final average score | Training updates |
|---|---:|---:|---:|---:|---:|---:|
| Original | 190 | 397.00 | 56,320 | 16.20 | 2,000 | 3,906 |
| Double | 170 | 377.20 | 41,580 | 326.40 | 44,120 | 2,474 |
| Huber | 180 | 397.20 | 53,980 | 173.00 | 24,440 | 4,827 |
| Clipping | 0 | 22.60 | 2,320 | 5.60 | 640 | 1,604 |
| Combined | 20 | 184.40 | 19,720 | 0.40 | 40 | 1,153 |

Source: [V3 training logs](../experiments/logs/v3/).

The Original and Huber configurations learned the strongest line-clearing policies on the selection seeds, but both experienced substantial regressions before the end of training. Double DQN produced a stronger final checkpoint than these two configurations on the selection seeds, although its best line-clearing checkpoint was weaker. The tested clipping threshold and combined configuration did not improve the strongest observed result. This does not imply that these techniques are generally ineffective; their behaviour depends on hyperparameters, data and training dynamics.

## 4. V4: reward design

The Huber configuration and basic feature set were used to compare line-based rewards, score-based rewards and potential-based shaping. The score-based reward assigns more weight to clearing multiple rows simultaneously. The shaping term uses board height, holes and bumpiness to provide feedback between line clears; its formulation is described in the [architecture document](architecture.md#reward-functions).

| Configuration | Best-lines episode | Best average lines | Score at best-lines checkpoint | Final average lines | Final average score | Training updates |
|---|---:|---:|---:|---:|---:|---:|
| Lines | 150 | 337.60 | 42,900 | 330.20 | 42,760 | 3,943 |
| Score | 200 | 398.40 | 48,580 | 398.40 | 48,580 | 2,118 |
| Lines + shaping | 140 | 396.60 | 43,720 | 112.00 | 16,600 | 5,508 |

Source: [V4 training logs](../experiments/logs/v4/).

For the unshaped line-reward run, the best-score checkpoint was selected at episode 170 (45,400 score and 333.40 lines). This differs from the best-lines checkpoint at episode 150. Separating the two selection criteria preserves different potentially useful policies.

The score-reward run improved abruptly near the end of training, but its strong selection-set result did not translate into equally strong performance on the final benchmark seeds. Shaping reached a higher best average line count than the unshaped V4 run, while ending with a weaker policy. It also collected more experience (22,285 placed pieces compared with 16,025 for the unshaped line-reward run), so the runs do not have equal numbers of optimization updates.

Neither reward change consistently outperformed the strongest V3 checkpoints on the final comparison.

## 5. V5: feature representation

The original representation used aggregate height, holes, bumpiness and lines cleared. V5 added maximum height, surface well depth and hole depth, comparing raw values against fixed board-size normalization. Both variants used Huber loss, line reward and no shaping.

| Feature set | Best-lines episode | Best average lines | Score at best-lines checkpoint | Final average lines | Final average score | Training pieces | Updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extended raw | 120 | 0.60 | 60 | 0.60 | 60 | 4,570 | 1,079 |
| Extended normalized | 190 | 34.20 | 3,500 | 27.80 | 2,860 | 11,660 | 2,852 |

Source: [V5 training logs](../experiments/logs/v5/).

Normalization improved the extended representation in this particular comparison, but neither extended model approached the best basic-feature agents. In live gameplay, the raw-feature agent was observed building very tall pillars, while the normalized agent tended to leave many holes. These observations are qualitative descriptions of the learned behaviour, not evidence that a specific feature or network weight caused the failures.

Several explanations are plausible. The extra features change the scale of network inputs and the optimization problem. Normalization using theoretical maxima can compress typical feature differences. The different input dimension also changes the initialization and early decisions. In addition, weak policies generate shorter games and fewer learning updates under a fixed-episode budget. Sparse line-clearing rewards can compound this effect. Further controlled experiments would be required to isolate these factors.

## 6. Final comparison on new piece sequences

The saved models below were compared on seeds 50-69, with greedy action selection and a maximum of 1,000 placed pieces per game. Every agent receives the same sequence of tetrominoes for each seed until its own game ends.

| Agent | Mean score | Mean lines | Mean pieces | Survival | Score standard deviation | Score / line |
|---|---:|---:|---:|---:|---:|---:|
| V3 Original best | 51,665 | 361.00 | 920.70 | 80% | 12,121.27 | 143.12 |
| V3 Huber best | 51,560 | 387.85 | 978.90 | 95% | 5,558.36 | 132.94 |
| V4 Lines best score | 47,860 | 350.90 | 891.15 | 85% | 15,039.46 | 136.39 |
| V4 Lines final | 49,465 | 375.95 | 950.90 | 85% | 8,433.22 | 131.57 |
| V4 Score best | 31,400 | 257.45 | 660.35 | 50% | 20,520.62 | 121.97 |
| V4 Shaped best | 41,425 | 376.00 | 955.90 | 90% | 8,505.34 | 110.17 |
| V5 Extended best | 0 | 0.00 | 20.45 | 0% | 0.00 | 0.00 |
| V5 Normalized best | 2,700 | 26.35 | 106.00 | 0% | 1,126.50 | 102.47 |
| Heuristic | 42,430 | 388.05 | 984.80 | 90% | 2,420.14 | 109.34 |

Source: [final comparison log](../experiments/logs/benchmarks/final_comparison.txt). The score-per-line values are rounded ratios; zero for V5 Extended follows the script's zero-denominator convention.

The highest mean score belongs to V3 Original, around 21.8% above the heuristic. V3 Huber scores approximately 21.5% above the heuristic, has nearly the same mean line count, and survives 19 of 20 games. Its score variability is lower than V3 Original's, making it a useful default showcase model. The heuristic remains an excellent baseline: its average line count, mean pieces and score consistency are stronger than the corresponding Huber figures, despite the lower score.

These results suggest that the neural agents can learn scoring-efficient placement patterns, not that every neural policy is better at survival. V3 Original has the largest score-per-line ratio in this comparison. The table also illustrates why a single evaluation metric or a single checkpoint-selection seed set is insufficient.

Reproduce the comparison with the distributed weights:

```bash
python -m experiments.compare_checkpoints
```

To evaluate a single model with the same seeds and piece limit:

```bash
python -m play --agent huber --episodes 20 --seed 50 --max-pieces 1000
```

The final comparison script evaluates nine policies; it is not an exhaustive benchmark of all archived and showcase checkpoints.

## 7. Training performance optimization

The development process also measured a fixed 512-transition profiling workload. The following are historical wall-clock measurements recorded during successive optimization stages (without cProfile enabled):

| Implementation stage | Time (s) | Steps/s |
|---|---:|---:|
| Original pipeline | 7.745 | 66.10 |
| Direct hard-drop calculation | 5.442 | 94.08 |
| Reuse action candidates | 3.239 | 158.07 |
| Batched feature extraction | 3.192 | 160.39 |
| Batched Bellman targets | 1.890 | 270.93 |

The final historical measurement was approximately 4.10 times as fast as the original (75.6% lower elapsed time). These are single-run development measurements, not averaged or hardware-independent performance claims. The historical profiler outputs are not included among the committed training logs, and the current profiler alone cannot reproduce the timing of the earlier implementations.

The current [`profile_training.py`](../experiments/profiling/profile_training.py) loads the Huber checkpoint, uses a fixed independent behaviour network, collects 512 transitions and performs 65 optimizer updates. To measure it on another machine:

```bash
python -m experiments.profiling.profile_training
python -m experiments.profiling.profile_training --profile
```

The second command includes profiling overhead, so its elapsed time should not be compared directly to unprofiled measurements. Regression tests preserve correctness checks independently of timing measurements.

## 8. Reproducing training and interpreting the results

The current trainer can run the relevant experimental configurations without changing the source code. For example, from the repository root:

```bash
python -m train --experiment original --episodes 200 --output-dir runs/original
python -m train --experiment huber --episodes 200 --output-dir runs/huber
python -m train --experiment huber --reward score --episodes 200 --output-dir runs/score
python -m train --experiment huber --shaping --episodes 200 --output-dir runs/shaped
python -m train --experiment huber --features extended --episodes 200 --output-dir runs/extended
python -m train --experiment huber --features extended_normalized --episodes 200 --output-dir runs/normalized
```

Use a new output directory for each repeated run with identical settings. The current trainer names new files with a `v5_` prefix regardless of the selected configuration. The commands reproduce experimental settings using the current implementation; exact reproduction of historical training trajectories may require the corresponding earlier Git revision, dependency versions and numerical environment. The saved checkpoints support evaluation without retraining.

Important limitations:

- A fixed number of episodes does not imply an equal number of environment transitions or optimizer updates. Stronger policies often generate more training data.
- The V3-V5 comparisons used a single controlled network initialization seed per configuration, not multiple independent training runs. Variation across evaluation games is not variation across training runs.
- Best checkpoints were selected using only five repeated evaluation seeds. The final benchmark uses different seeds but is still a finite sample with a fixed game-length limit.
- The feature representation is lossy, and a low TD loss does not guarantee high game scores.
- Earlier logs preserve the results of development iterations, but not every historical code configuration or intermediate benchmark is recorded as a standalone artifact.

Future work could compare equal transition budgets and multiple training seeds, investigate the scale and usefulness of individual features, and test alternative learning algorithms. The main result of this project is a working, tested and reproducible evaluation pipeline, together with both successful and unsuccessful learned policies.
