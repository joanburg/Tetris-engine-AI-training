import numpy as np
import torch
from game.engine import TetrisEngine
from agents.heuristic_agent import HeuristicAgent
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from agents.random_agent import RandomAgent


def main():
    engine = TetrisEngine()

    model = AfterstateNetwork()
    
    model.load_state_dict(
        torch.load(
            "checkpoints/trained_v2_ep200.pth",
            weights_only=True,
            map_location="cpu"
        )
    )
    
    model.eval()
    
    agent = NeuralAgent(model)
    
    scores = []
    lines = []
    pieces = []

    for episode in range(5):
        engine.reset(seed=episode)

        while not engine.game_over and engine.pieces_placed < 1000:
            action = agent.choose_action(engine)
            engine.step(*action)

        scores.append(engine.score)
        lines.append(engine.lines_cleared)
        pieces.append(engine.pieces_placed)

        print(
            f"Episode {episode + 1}: "
            f"Score={engine.score}, "
            f"Lines={engine.lines_cleared}, "
            f"Pieces={engine.pieces_placed}, "
            f"Game over={engine.game_over}"
        )

    print("\n--- FINAL RESULTS ---")
    print("Episodes:", len(scores))
    print("Average score:", np.mean(scores))
    print("Maximum score:", np.max(scores))
    print("Average lines cleared:", np.mean(lines))
    print("Average pieces placed:", np.mean(pieces))
    print("Maximum pieces placed:", np.max(pieces))
    print("Score standard deviation:", np.std(scores))


if __name__ == "__main__":
    main()