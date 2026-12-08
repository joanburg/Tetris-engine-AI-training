from pathlib import Path
import numpy as np
import torch

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from training.replay_buffer import ReplayBuffer
from evaluation.benchmark import evaluate_agent
from training.trainer import collect_transition, optimize_batch


def main():

    evaluation_interval = 1

    best_result = (-float("inf"), -float("inf"))
    
    best_checkpoint = Path("checkpoints/test_best.pth")
    best_checkpoint.parent.mkdir(parents=True, exist_ok=True)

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
    
    evaluation_agent = NeuralAgent(online_model, seed=789)

    for episode in range(3):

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

        if (episode + 1) % evaluation_interval == 0:
        
            online_model.eval()
        
            data = evaluate_agent(
                evaluation_agent,
                seeds=range(5),
                max_pieces=1000,
                verbose=False
            )
        
            online_model.train()
        
            current = (
                data["average_lines"],
                data["average_score"]
            )
        
            print(
                f"[EVALUATION] "
                f"Avg. lines={current[0]:.2f}, "
                f"Avg. score={current[1]:.2f}"
            )
        
            if current > best_result:
                best_result = current
        
                torch.save(
                    online_model.state_dict(),
                    best_checkpoint
                )
        
                print("[CHECKPOINT] New best model saved!")
            else:
                print("[CHECKPOINT] Previous best retained.")
        
            Path("checkpoints").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()