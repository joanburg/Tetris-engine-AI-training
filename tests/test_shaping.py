import random
import math

from game.engine import TetrisEngine
from environment.features import get_action_candidates
from environment.rewards import board_potential
from training.trainer import (
    collect_transition,
    collect_transition_cached,
)


def main():
    engine = TetrisEngine(seed=42)
    reference_engine = TetrisEngine(seed=42)
    candidates = get_action_candidates(engine)

    rng = random.Random(42)
    gamma = 0.99

    discounted_shaping = 0.0
    nonzero_terms = 0

    for step in range(1000):
        action = rng.choice(candidates.actions)

        potential_before = board_potential(engine.board)

        reference = collect_transition(
            reference_engine, action, shaping=True
        )

        transition, candidates = collect_transition_cached(
            engine, action, candidates, shaping=True
        )

        base_reward = float(transition.features[-1])

        potential_after = (
            0.0 if engine.game_over
            else board_potential(engine.board)
        )

        shaping_term = transition.reward - base_reward

        assert math.isclose(
            shaping_term,
            gamma * potential_after - potential_before,
            abs_tol=1e-9
        )

        assert math.isclose(
            reference.reward, transition.reward,
            abs_tol=1e-9
        )

        if abs(shaping_term) > 1e-9:
            nonzero_terms += 1

        discounted_shaping += gamma**step * shaping_term

        if transition.terminated:
            break

    assert engine.game_over
    assert nonzero_terms > 0
    assert abs(discounted_shaping) < 1e-8

    print("Pieces placed:", engine.pieces_placed)
    print("Discounted shaping:", discounted_shaping)
    print("Reward shaping test passed!")


if __name__ == "__main__":
    main()