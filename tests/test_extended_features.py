import torch
import math
import pytest

from game.engine import TetrisEngine
from environment.features import get_action_candidates
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from training.trainer import (
    collect_transition_cached,
    optimize_batch,
)


@pytest.mark.parametrize(
    "feature_set",
    ["extended", "extended_normalized"]
)
def test_extended_features(feature_set):
    torch.manual_seed(42)

    engine = TetrisEngine(seed=42)

    model = AfterstateNetwork(input_dim=7)

    target_model = AfterstateNetwork(input_dim=7)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)

    agent = NeuralAgent(
        model,
        seed=42,
        feature_set=feature_set
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    candidates = get_action_candidates(
        engine, feature_set=feature_set
    )

    print("Initial candidates:", candidates.features.shape)

    assert candidates.features.shape[1] == 7

    # Verify both standalone and cached greedy selection.
    assert agent.choose_action(engine) == agent.choose_action(
        engine, candidates=candidates
    )

    batch = []

    while not engine.game_over and engine.pieces_placed < 1000:

        action = agent.choose_action(
            engine,
            epsilon=1.0,
            candidates=candidates
        )

        transition, candidates = collect_transition_cached(
            engine, action, candidates
        )

        assert transition.features.shape == (7,)
        assert transition.next_features.shape[1] == 7
        assert candidates.feature_set == feature_set

        batch.append(transition)

    assert engine.game_over
    assert candidates.features.shape == (0, 7)

    print("Collected experiences:", len(batch))
    print("Terminal candidates:", candidates.features.shape)

    loss = optimize_batch(
        batch,
        model,
        target_model,
        optimizer,
        huber_loss=True
    )

    assert math.isfinite(loss)

    print("Optimization loss:", loss)
    print("Extended feature test passed!")