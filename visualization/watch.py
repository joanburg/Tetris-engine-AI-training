import argparse
from pathlib import Path

import pygame
import torch

from game.engine import TetrisEngine
from environment.features import FEATURE_COUNTS
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent
from visualization.renderer import TetrisRenderer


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


def load_agent(name: str):

    if name == "heuristic":
        return HeuristicAgent()

    if name == "random":
        return RandomAgent()

    filename, feature_set = CHECKPOINTS[name]

    checkpoint_dir = (
        Path(__file__).resolve().parents[1] / "checkpoints"
    )

    checkpoint_path = checkpoint_dir / filename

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
        seed=789,
        feature_set=feature_set
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--agent",
        choices=["heuristic", "random", *CHECKPOINTS.keys()],
        default="huber"
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    agent = load_agent(args.agent)
    engine = TetrisEngine(seed=args.seed)

    pygame.init()

    try:
        renderer = TetrisRenderer(
            rows=engine.board.rows,
            cols=engine.board.cols
        )

        clock = pygame.time.Clock()

        running = True
        paused = False

        delay_ms = 250
        elapsed_ms = 0

        while running:

            dt = clock.tick(60)

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        elapsed_ms = 0

                    elif event.key == pygame.K_UP:
                        delay_ms = max(50, delay_ms - 50)

                    elif event.key == pygame.K_DOWN:
                        delay_ms = min(2000, delay_ms + 50)

                    elif event.key == pygame.K_r:
                        engine.reset(seed=args.seed)
                        paused = False
                        elapsed_ms = 0

            if not running:
                break

            if not paused and not engine.game_over:

                elapsed_ms += dt

                if elapsed_ms >= delay_ms:

                    action = agent.choose_action(engine)
                    engine.step(*action)

                    elapsed_ms = 0

            renderer.render(
                engine,
                agent_name=args.agent,
                paused=paused,
                delay_ms=delay_ms
            )

    finally:
        pygame.quit()


if __name__ == "__main__":
    main()