import numpy as np

from game.engine import TetrisEngine


def evaluate_agent(
    agent, seeds: range = range(5), max_pieces: int = 1000, verbose: bool = True
) -> dict[str, float]:
    if len(seeds) == 0:
        raise ValueError("At least one seed is required.")

    if max_pieces < 1:
        raise ValueError("max_pieces must be positive.")
    engine = TetrisEngine()

    scores = []
    lines = []
    pieces = []
    deaths = 0

    for seed in seeds:
        engine.reset(seed)

        while not engine.game_over and engine.pieces_placed < max_pieces:
            action = agent.choose_action(engine)
            engine.step(*action)

        scores.append(engine.score)
        lines.append(engine.lines_cleared)
        pieces.append(engine.pieces_placed)

        if engine.game_over:
            deaths += 1
        if verbose:
            print(
                f"Seed {seed}: "
                f"Score={engine.score}, "
                f"Lines={engine.lines_cleared}, "
                f"Pieces={engine.pieces_placed}, "
                f"Game over={engine.game_over}"
            )

    return {
        "episodes": len(scores),
        "average_score": np.mean(scores),
        "average_lines": np.mean(lines),
        "average_pieces": np.mean(pieces),
        "maximum_score": np.max(scores),
        "max_pieces": np.max(pieces),
        "score_std": np.std(scores),
        "median_score": np.median(scores),
        "survival_rate": (len(seeds) - deaths) / len(seeds),
    }
