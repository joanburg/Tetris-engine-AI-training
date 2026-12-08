import torch
import torch.nn as nn
import numpy as np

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

def collect_transition(engine: TetrisEngine, action: tuple[int, int]) -> Transition:

    result = engine.simulate_action(*action)
    features = extract_afterstate_features(result)

    reward = float(engine.step(*action))
    terminated = engine.game_over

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

    if double_dqn:
        targets = torch.tensor(
            [calculate_double_target(t, online_model, target_model, gamma) for t in batch],
            dtype=torch.float32,
        )
    else:
        targets = torch.tensor(
            [calculate_target(t, target_model, gamma) for t in batch],
            dtype=torch.float32,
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
           max_norm=1.0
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
    candidates: ActionCandidates
) -> tuple[Transition, ActionCandidates]:
    action_idx = candidates.actions.index(action)
    features = candidates.features[action_idx].copy()

    reward = float(engine.step(*action))
    terminated = engine.game_over

    next_candidates = get_action_candidates(engine)

    transition = Transition(
        features=features,
        reward=reward,
        next_features=next_candidates.features,
        terminated=terminated,
    )

    return transition, next_candidates