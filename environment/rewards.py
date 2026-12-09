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