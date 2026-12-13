import argparse

from agents.loader import AGENT_NAMES, load_agent
from evaluation.benchmark import evaluate_agent


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Tetris agent without graphics."
    )

    parser.add_argument(
        "--agent",
        choices=AGENT_NAMES,
        default="huber"
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-pieces", type=int, default=1000)
    parser.add_argument("--quiet", action="store_true")

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be positive")

    if args.max_pieces < 1:
        parser.error("--max-pieces must be positive")

    agent = load_agent(args.agent)

    seeds = range(
        args.seed,
        args.seed + args.episodes
    )

    print(f"Agent: {args.agent}")
    print(f"Episodes: {args.episodes}")
    print(f"Maximum pieces: {args.max_pieces}")

    results = evaluate_agent(
        agent,
        seeds=seeds,
        max_pieces=args.max_pieces,
        verbose=not args.quiet
    )

    print("\n--- FINAL RESULTS ---")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()