import argparse
import cProfile
import pstats
from copy import deepcopy
from time import perf_counter

import torch

from environment.features import get_action_candidates
from training.trainer import collect_transition_cached, optimize_batch
from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from training.replay_buffer import ReplayBuffer
from training.trainer import collect_transition, optimize_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)

    online_model = AfterstateNetwork()
    online_model.load_state_dict(
        torch.load(
            "checkpoints/v3_huber_200ep_best.pth",
            weights_only=True,
            map_location="cpu"
        )
    )

    target_model = deepcopy(online_model)
    target_model.eval()
    target_model.requires_grad_(False)

    behavior_model = deepcopy(online_model)
    behavior_model.eval()

    agent = NeuralAgent(behavior_model, seed=123)

    replay_buffer = ReplayBuffer(capacity=10000, seed=456)

    optimizer = torch.optim.Adam(
        online_model.parameters(),
        lr=0.001
    )

    seed = 1000
    engine = TetrisEngine(seed=seed)

    total_steps = 512
    updates = 0

    profiler = cProfile.Profile()

    if args.profile:
        profiler.enable()

    start = perf_counter()
    
    candidates = get_action_candidates(engine)
    
    for step in range(1, total_steps + 1):
    
        if engine.game_over:
            seed += 1
            engine.reset(seed=seed)
            candidates = get_action_candidates(engine)
    
        action = agent.choose_action(
            engine,
            epsilon=0.05,
            candidates=candidates
        )
    
        transition, candidates = collect_transition_cached(
            engine, action, candidates
        )
    
        replay_buffer.add(transition)

        if len(replay_buffer) >= 256 and step % 4 == 0:
            batch = replay_buffer.sample(64)

            optimize_batch(
                batch,
                online_model,
                target_model,
                optimizer,
                huber_loss=True
            )

            updates += 1

    elapsed = perf_counter() - start

    if args.profile:
        profiler.disable()

    print(f"Total steps: {total_steps}")
    print(f"Optimization updates: {updates}")
    print(f"Execution time: {elapsed:.3f} seconds")
    print(f"Steps per second: {total_steps / elapsed:.2f}")

    if args.profile:
        pstats.Stats(profiler).strip_dirs().sort_stats(
            "cumulative"
        ).print_stats(30)


if __name__ == "__main__":
    main()