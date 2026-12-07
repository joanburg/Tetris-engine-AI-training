import numpy as np

from game.engine import TetrisEngine
from agents.random_agent import RandomAgent


def main():
    engine = TetrisEngine()
    agent = RandomAgent(seed=123)

    scores = []
    lines = []
    pieces = []

    for episode in range(100):
        engine.reset(seed=episode)

        while not engine.game_over and engine.pieces_placed < 10000:
            action = agent.choose_action(engine)
            engine.step(*action)

        scores.append(engine.score)
        lines.append(engine.lines_cleared)
        pieces.append(engine.pieces_placed)

    print("Episodes:", len(scores))
    print("Average score:", np.mean(scores))
    print("Maximum score:", np.max(scores))
    print("Average lines cleared:", np.mean(lines))
    print("Average pieces placed:", np.mean(pieces))
    print("Maximum pieces placed:", np.max(pieces))
    print("Score standard deviation:", np.std(scores))


if __name__ == "__main__":
    main()