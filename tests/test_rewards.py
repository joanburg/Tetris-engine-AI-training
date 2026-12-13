from game.engine import TetrisEngine
from game.pieces import PieceType
from environment.rewards import calculate_reward
from environment.features import get_action_candidates
from training.trainer import (
    collect_transition,
    collect_transition_cached,
)


def main():
    scores = [0, 100, 300, 500, 800]

    for lines, score in enumerate(scores):
        assert calculate_reward(lines, score, "lines") == float(lines)
        assert calculate_reward(lines, score, "score") == score / 100

    # Find a reproducible game starting with an O piece.
    seed = next(
        seed for seed in range(100)
        if TetrisEngine(seed=seed).current_piece == PieceType.O
    )

    for mode, expected in [("lines", 2.0), ("score", 3.0)]:

        for cached in [False, True]:
            engine = TetrisEngine(seed=seed)

            # Prepare two rows with a gap for the O piece.
            engine.board._grid[-2:, 2:] = 1

            action = (0, 0)

            if cached:
                candidates = get_action_candidates(engine)

                transition, _ = collect_transition_cached(
                    engine, action, candidates,
                    reward_mode=mode
                )
            else:
                transition = collect_transition(
                    engine, action, reward_mode=mode
                )

            assert engine.lines_cleared == 2
            assert engine.score == 300
            assert transition.reward == expected

    print("All reward comparisons passed!")


if __name__ == "__main__":
    main()