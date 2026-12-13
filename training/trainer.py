import torch
import torch.nn as nn
import numpy as np

from environment.rewards import calculate_reward, calculate_shaped_reward, board_potential
from game.engine import TetrisEngine
from environment.features import extract_afterstate_features
from training.replay_buffer import Transition
from models.networks import AfterstateNetwork
from environment.features import ActionCandidates, get_action_candidates

def calculate_target(transition: Transition, target_model: AfterstateNetwork, gamma: float = 0.99) -> float:

    if transition.terminated:
        return transition.reward

    next_features = torch.from_numpy(transition.next_features)

    with torch.no_grad():
        pred = target_model(next_features)
        max_val = pred.max().item()

    return transition.reward + gamma * max_val

def collect_transition(
    engine: TetrisEngine,
    action: tuple[int, int],
    reward_mode: str = "lines",
    shaping: bool = False,
    gamma: float = 0.99
) -> Transition:

    result = engine.simulate_action(*action)
    features = extract_afterstate_features(result)

    score_before = engine.score
    potential_before = (
        board_potential(engine.board)
        if shaping else 0.0
    )

    lines_cleared = engine.step(*action)
    score_gained = engine.score - score_before

    reward = calculate_reward(
        lines_cleared, score_gained, reward_mode
    )

    terminated = engine.game_over

    if shaping:
        potential_after = (
            0.0 if terminated
            else board_potential(engine.board)
        )

        reward = calculate_shaped_reward(
            reward,
            potential_before,
            potential_after,
            gamma
        )

    if terminated:
        next_features = np.empty((0, 4), dtype=np.float32)
    else:
        next_afterstates = engine.get_afterstates()

        next_features = np.stack([
            extract_afterstate_features(result)
            for result in next_afterstates.values()
        ])

    return Transition(
        features=features,
        reward=reward,
        next_features=next_features,
        terminated=terminated
    )

def optimize_batch(
    batch: list[Transition],
    online_model: AfterstateNetwork,
    target_model: AfterstateNetwork,
    optimizer: torch.optim.Optimizer,
    gamma: float = 0.99,
    double_dqn: bool = False,
    huber_loss: bool = False,
    max_grad_norm: float | None = None
) -> float:
    
    features = torch.from_numpy(np.stack([t.features for t in batch]))
    predictions = online_model(features)

    targets = calculate_batch_targets(
    batch,
    online_model,
    target_model,
    gamma=gamma,
    double_dqn=double_dqn
    )

    if huber_loss:
        loss_fn = nn.HuberLoss(delta=1.0)
    else:
        loss_fn = nn.MSELoss()

    loss = loss_fn(predictions, targets)
    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
         nn.utils.clip_grad_norm_(
           online_model.parameters(),
           max_norm=max_grad_norm
        )
    optimizer.step()

    return loss.item()


def calculate_double_target(transition: Transition, online_model: AfterstateNetwork, target_model: AfterstateNetwork, gamma: float = 0.99) -> float:
    if transition.terminated:
        return transition.reward

    next_features = torch.from_numpy(transition.next_features)

    with torch.no_grad():
        online_preds = online_model(next_features)
        best_idx = torch.argmax(online_preds)

        target_preds = target_model(next_features)
        target_val = target_preds[best_idx].item()

    return transition.reward + gamma * target_val

def collect_transition_cached(
    engine: TetrisEngine,
    action: tuple[int, int],
    candidates: ActionCandidates,
    reward_mode: str = "lines",
    shaping: bool = False,
    gamma: float = 0.99
) -> tuple[Transition, ActionCandidates]:
    action_idx = candidates.actions.index(action)
    features = candidates.features[action_idx].copy()
    
    score_before = engine.score
    potential_before = (
        board_potential(engine.board)
        if shaping else 0.0
    )
    lines_cleared = engine.step(*action)
    score_gained = engine.score - score_before
    reward = calculate_reward(lines_cleared,score_gained,reward_mode)
    
    terminated = engine.game_over

    if shaping:
        potential_after = (
            0.0 if terminated
            else board_potential(engine.board)
        )
    
        reward = calculate_shaped_reward(
            reward,
            potential_before,
            potential_after,
            gamma
        )

    next_candidates = get_action_candidates(engine, feature_set=candidates.feature_set)

    transition = Transition(
        features=features,
        reward=reward,
        next_features=next_candidates.features,
        terminated=terminated,
    )

    return transition, next_candidates

def calculate_batch_targets(
    batch: list[Transition],
    online_model: AfterstateNetwork,
    target_model: AfterstateNetwork,
    gamma: float = 0.99,
    double_dqn: bool = False
) -> torch.Tensor:
    targets = torch.tensor(
        [t.reward for t in batch],
        dtype=torch.float32
    )

    non_terminal_indices = [
        i for i, t in enumerate(batch)
        if not t.terminated
    ]
    if not non_terminal_indices:
        return targets

    next_arrays = [
        batch[i].next_features
        for i in non_terminal_indices
    ]
    sizes = [arr.shape[0] for arr in next_arrays]
    combined_next_features = torch.from_numpy(
        np.concatenate(next_arrays, axis=0)
    )

    with torch.no_grad():
        target_preds = target_model(combined_next_features)
        target_groups = torch.split(target_preds, sizes)

        if double_dqn:
            online_preds = online_model(combined_next_features)
            online_groups = torch.split(online_preds, sizes)
            next_values = torch.stack([
                target_group[torch.argmax(online_group)]
                for online_group, target_group in zip(online_groups, target_groups)
            ])
        else:
            next_values = torch.stack([
                target_group.max()
                for target_group in target_groups
            ])

    targets[non_terminal_indices] += gamma * next_values
    return targets