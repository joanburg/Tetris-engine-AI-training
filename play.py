import torch

from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from evaluation.benchmark import evaluate_agent


def main():
    model = AfterstateNetwork()

    model.load_state_dict(
        torch.load(
            "checkpoints/trained_v2_ep150.pth",
            weights_only=True,
            map_location="cpu"
        )
    )

    model.eval()
    agent = NeuralAgent(model)

    results = evaluate_agent(
        agent,
        seeds=range(5),
        max_pieces=1000
    )

    for name, value in results.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()