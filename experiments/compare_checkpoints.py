import torch

from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from agents.heuristic_agent import HeuristicAgent
from evaluation.benchmark import evaluate_agent


CHECKPOINTS = {
    "Previous best (V2)": "trained_v2_ep150.pth",
    "Original best": "v3_original_200ep_best.pth",
    "Huber best": "v3_huber_200ep_best.pth",
    "Double best": "v3_double_200ep_best.pth",
    "Double final": "v3_double_200ep_final.pth",
}


def main():
    seeds = range(20, 30)

    for name, filename in CHECKPOINTS.items():
        model = AfterstateNetwork()

        model.load_state_dict(
            torch.load(
                f"checkpoints/{filename}",
                weights_only=True,
                map_location="cpu"
            )
        )

        model.eval()
        agent = NeuralAgent(model, seed=789)

        results = evaluate_agent(
            agent,
            seeds=seeds,
            max_pieces=1000,
            verbose=False
        )

        print(f"\n--- {name} ---")

        for key, value in results.items():
            print(f"{key}: {value:.4f}")

    results = evaluate_agent(
        HeuristicAgent(),
        seeds=seeds,
        max_pieces=1000,
        verbose=False
    )

    print("\n--- Heuristic ---")

    for key, value in results.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()