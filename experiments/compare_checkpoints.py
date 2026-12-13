import torch

from environment.features import FEATURE_COUNTS
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from agents.heuristic_agent import HeuristicAgent
from evaluation.benchmark import evaluate_agent


CHECKPOINTS = {
    "V3 Original best": (
        "v3_original_200ep_best.pth",
        "basic"
    ),
    "V3 Huber best": (
        "v3_huber_200ep_best.pth",
        "basic"
    ),
    "V4 Lines best score": (
        "v4_huber_lines_200ep_best_score.pth",
        "basic"
    ),
    "V4 Lines final": (
        "v4_huber_lines_200ep_final.pth",
        "basic"
    ),
    "V4 Score best": (
        "v4_huber_score_200ep_best.pth",
        "basic"
    ),
    "V4 Shaped best": (
        "v4_huber_lines_shaped_200ep_best.pth",
        "basic"
    ),
    "V5 Extended best": (
        "v5_huber_lines_extended_200ep_best.pth",
        "extended"
    ),
    "V5 Normalized best": (
        "v5_huber_lines_extended_normalized_200ep_best.pth",
        "extended_normalized"
    ),
}


def print_results(name, results):
    score_per_line = (
        results["average_score"] / results["average_lines"]
        if results["average_lines"] > 0
        else 0.0
    )

    print(f"\n--- {name} ---")

    for key, value in results.items():
        print(f"{key}: {value:.4f}")

    print(f"score_per_line: {score_per_line:.4f}")


def main():
    seeds = range(50, 70)
    max_pieces = 1000

    print(f"Evaluation seeds: {seeds.start}-{seeds.stop - 1}")
    print(f"Episodes per agent: {len(seeds)}")
    print(f"Maximum pieces per episode: {max_pieces}")

    for name, (filename, feature_set) in CHECKPOINTS.items():

        model = AfterstateNetwork(
            input_dim=FEATURE_COUNTS[feature_set]
        )

        model.load_state_dict(
            torch.load(
                f"checkpoints/{filename}",
                weights_only=True,
                map_location="cpu"
            )
        )

        model.eval()

        agent = NeuralAgent(
            model,
            seed=789,
            feature_set=feature_set
        )

        results = evaluate_agent(
            agent,
            seeds=seeds,
            max_pieces=max_pieces,
            verbose=False
        )

        print_results(name, results)

    results = evaluate_agent(
        HeuristicAgent(),
        seeds=seeds,
        max_pieces=max_pieces,
        verbose=False
    )

    print_results("Heuristic", results)


if __name__ == "__main__":
    main()