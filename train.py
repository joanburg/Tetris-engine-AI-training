from pathlib import Path
import numpy as np
import torch

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from training.replay_buffer import ReplayBuffer
from training.trainer import collect_transition, optimize_batch


def main():
    torch.manual_seed(42)

    engine = TetrisEngine()

    online_model = AfterstateNetwork()
    target_model = AfterstateNetwork()

    target_model.load_state_dict(online_model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)

    agent = NeuralAgent(online_model, seed=123)
    replay_buffer = ReplayBuffer(capacity=10000, seed=456)

    optimizer = torch.optim.Adam(
        online_model.parameters(),
        lr=0.001
    )

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.98

    total_steps = 0
    optimization_steps = 0

    Path("checkpoints").mkdir(exist_ok=True)

    for episode in range(200):

        engine.reset(seed=1000 + episode)
        losses = []

        while not engine.game_over and engine.pieces_placed < 1000:

            action = agent.choose_action(engine, epsilon)

            transition = collect_transition(engine, action)
            replay_buffer.add(transition)

            total_steps += 1

            if len(replay_buffer) >= 256 and total_steps % 4 == 0:

                batch = replay_buffer.sample(64)

                loss = optimize_batch(
                    batch,
                    online_model,
                    target_model,
                    optimizer
                )

                losses.append(loss)
                optimization_steps += 1

                if optimization_steps % 100 == 0:
                    target_model.load_state_dict(
                        online_model.state_dict()
                    )

        average_loss = np.mean(losses) if losses else None

        print(
            f"Episode {episode + 1}: "
            f"Score={engine.score}, "
            f"Lines={engine.lines_cleared}, "
            f"Pieces={engine.pieces_placed}, "
            f"Epsilon={epsilon:.3f}, "
            f"Loss={average_loss}, "
            f"Updates={optimization_steps}"
        )

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (episode + 1) in (30, 100, 150, 200):
            torch.save(
                online_model.state_dict(),
                f"checkpoints/trained_v2_ep{episode + 1}.pth"
            )

    Path("checkpoints").mkdir(exist_ok=True)

    torch.save(
        online_model.state_dict(),
        "checkpoints/trained_v1.pth"
    )


if __name__ == "__main__":
    main()