import argparse

import pygame

from agents.loader import AGENT_NAMES, load_agent
from game.engine import TetrisEngine
from visualization.renderer import TetrisRenderer

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--agent",
        choices=AGENT_NAMES,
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