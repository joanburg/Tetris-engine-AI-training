from game.board import Board
from environment.features import extract_features

def calculate_reward(
    lines_cleared: int,
    score_gained: int,
    mode: str = "lines"
) -> float:
    if mode == "lines":
        return float(lines_cleared)
    elif mode == "score":
        return score_gained / 100
    raise ValueError("Not a supported reward mode")

def board_potential(board: Board) -> float:
    weights = [-0.05, -0.10, -0.03]
    features = extract_features(board)
    return float(weights @ features)


def calculate_shaped_reward(
    base_reward: float,
    potential_before: float,
    potential_after: float,
    gamma: float = 0.99
) -> float:
    return base_reward + gamma * potential_after - potential_before