from agents.loader import load_agent
from evaluation.benchmark import evaluate_agent


BENCHMARK_AGENTS = {
    "V3 Original best": "original",
    "V3 Huber best": "huber",
    "V4 Lines best score": "v4-lines-score",
    "V4 Lines final": "v4-lines-final",
    "V4 Score best": "v4-score",
    "V4 Shaped best": "v4-shaped",
    "V5 Extended best": "v5-raw",
    "V5 Normalized best": "v5-norm",
    "Heuristic": "heuristic",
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

    for name, agent_name in BENCHMARK_AGENTS.items():
        agent = load_agent(agent_name)

        results = evaluate_agent(
            agent,
            seeds=seeds,
            max_pieces=max_pieces,
            verbose=False
        )

        print_results(name, results)


if __name__ == "__main__":
    main()