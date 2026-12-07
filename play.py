from game.engine import TetrisEngine
from agents.random_agent import RandomAgent


def main():
    engine = TetrisEngine(seed=42)
    agent = RandomAgent(seed=123)

    while not engine.game_over:
        action = agent.choose_action(engine)
        engine.step(*action)

    print(engine.board)
    print("Final score:", engine.score)
    print("Lines cleared:", engine.lines_cleared)
    print("Pieces placed:", engine.pieces_placed)


if __name__ == "__main__":
    main()