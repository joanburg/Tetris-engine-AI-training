from pathlib import Path

import torch

from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.neural_agent import NeuralAgent
from environment.features import FEATURE_COUNTS
from models.networks import AfterstateNetwork


CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "showcase"
)

CHECKPOINTS = {
    "huber": (
        "v3_huber_200ep_best.pth",
        "basic"
    ),
    "original": (
        "v3_original_200ep_best.pth",
        "basic"
    ),
    "v4-lines-final": (
        "v4_huber_lines_200ep_final.pth",
        "basic"
    ),
    "v4-lines-best": (
        "v4_huber_lines_200ep_best.pth",
        "basic"
    ),
    "v4-lines-score": (
        "v4_huber_lines_200ep_best_score.pth",
        "basic"
    ),
    "v4-shaped": (
        "v4_huber_lines_shaped_200ep_best.pth",
        "basic"
    ),
    "v4-score": (
        "v4_huber_score_200ep_best.pth",
        "basic"
    ),
    "double": (
        "v3_double_200ep_best.pth",
        "basic"
    ),
    "double-final": (
        "v3_double_200ep_final.pth",
        "basic"
    ),
    "v5-norm": (
        "v5_huber_lines_extended_normalized_200ep_best.pth",
        "extended_normalized"
    ),
    "v5-raw": (
        "v5_huber_lines_extended_200ep_best.pth",
        "extended"
    ),
}

AGENT_NAMES = (
    "heuristic",
    "random",
    *CHECKPOINTS.keys()
)


def load_agent(
    name: str,
    seed: int | None = 789
) -> RandomAgent | HeuristicAgent | NeuralAgent:
    """Create an agent using the requested configuration."""

    if name == "heuristic":
        return HeuristicAgent()

    if name == "random":
        return RandomAgent(seed=seed)

    if name not in CHECKPOINTS:
        raise ValueError(f"Unknown agent: {name}")

    filename, feature_set = CHECKPOINTS[name]
    checkpoint_path = CHECKPOINT_DIR / filename

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = AfterstateNetwork(
        input_dim=FEATURE_COUNTS[feature_set]
    )

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            weights_only=True,
            map_location="cpu"
        )
    )

    model.eval()

    return NeuralAgent(
        model,
        seed=seed,
        feature_set=feature_set
    )