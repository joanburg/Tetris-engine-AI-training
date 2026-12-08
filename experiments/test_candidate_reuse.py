import numpy as np
import torch

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from environment.features import get_action_candidates
from training.trainer import (
    collect_transition,
    collect_transition_cached,
)


def main():
    torch.manual_seed(42)

    model = AfterstateNetwork()
    model.eval()

    original_engine = TetrisEngine(seed=42)
    cached_engine = TetrisEngine(seed=42)

    original_agent = NeuralAgent(model, seed=123)
    cached_agent = NeuralAgent(model, seed=123)

    candidates = get_action_candidates(cached_engine)

    seed = 42

    for step in range(300):

        if original_engine.game_over:
            seed += 1
            original_engine.reset(seed=seed)
            cached_engine.reset(seed=seed)
            candidates = get_action_candidates(cached_engine)

        original_action = original_agent.choose_action(
            original_engine, epsilon=0.3
        )

        cached_action = cached_agent.choose_action(
            cached_engine, epsilon=0.3,
            candidates=candidates
        )

        assert original_action == cached_action

        original_transition = collect_transition(
            original_engine, original_action
        )

        cached_transition, candidates = collect_transition_cached(
            cached_engine, cached_action, candidates
        )

        assert np.array_equal(
            original_transition.features,
            cached_transition.features
        )

        assert np.array_equal(
            original_transition.next_features,
            cached_transition.next_features
        )

        assert original_transition.reward == cached_transition.reward
        assert original_transition.terminated == cached_transition.terminated

        assert np.array_equal(
            original_engine.board._grid,
            cached_engine.board._grid
        )

        assert original_engine.current_piece == cached_engine.current_piece

    print("All 300 transition comparisons passed!")


if __name__ == "__main__":
    main()