from pathlib import Path
import numpy as np
import torch
import argparse

from environment.features import get_action_candidates, FEATURE_COUNTS
from training.trainer import collect_transition_cached, optimize_batch
from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from training.replay_buffer import ReplayBuffer
from evaluation.benchmark import evaluate_agent

EXPERIMENTS = {
    "original": {
        "double_dqn": False,
        "huber_loss": False,
        "max_grad_norm": None
    },
    "double": {
        "double_dqn": True,
        "huber_loss": False,
        "max_grad_norm": None
    },
    "huber": {
        "double_dqn": False,
        "huber_loss": True,
        "max_grad_norm": None
    },
    "clipping": {
        "double_dqn": False,
        "huber_loss": False,
        "max_grad_norm": 1.0
    },
    "combined": {
        "double_dqn": True,
        "huber_loss": True,
        "max_grad_norm": 1.0
    }
}

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment", choices=list(EXPERIMENTS.keys()), default="original")
    parser.add_argument("--reward", choices=["lines", "score"], default="lines")
    parser.add_argument("--shaping", action="store_true")
    parser.add_argument("--features", choices=list(FEATURE_COUNTS.keys()), default="basic")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"), help="Directory for generated training checkpoints")
    
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be positive")

    if args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    
    config = EXPERIMENTS[args.experiment]
    
    print("Experiment:", args.experiment)
    print("Configuration:", config)
    print("Reward mode:", args.reward)
    print("Reward shaping:", args.shaping)
    print("Feature set:", args.features)

    evaluation_interval = args.eval_interval

    shaping_suffix = "_shaped" if args.shaping else ""

    prefix = (f"v5_{args.experiment}_{args.reward}" f"{shaping_suffix}_{args.features}_{args.episodes}ep")

    output_dir = args.output_dir.resolve()
    
    published_dir = (
        Path(__file__).resolve().parent / "checkpoints"
    ).resolve()
    
    if (
        output_dir == published_dir
        or published_dir in output_dir.parents
    ):
        parser.error(
            "Training outputs cannot be saved inside checkpoints/."
        )
    
    best_checkpoint = output_dir / f"{prefix}_best.pth"
    final_checkpoint = output_dir / f"{prefix}_final.pth"
    best_score_checkpoint = output_dir / f"{prefix}_best_score.pth"
    
    if any(
        path.exists()
        for path in (
            best_checkpoint,
            final_checkpoint,
            best_score_checkpoint
        )
    ):
        parser.error(
            "Training checkpoints already exist. "
            "Choose a different --output-dir."
        )
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Output directory:", output_dir)

    torch.manual_seed(42)

    engine = TetrisEngine()

    input_dim = FEATURE_COUNTS[args.features]

    online_model = AfterstateNetwork(input_dim=input_dim)
    target_model = AfterstateNetwork(input_dim=input_dim)

    target_model.load_state_dict(online_model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)

    agent = NeuralAgent(online_model, seed=123, feature_set=args.features)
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

    gamma = 0.99
    
    evaluation_agent = NeuralAgent(online_model, seed=789, feature_set=args.features)

    online_model.eval()

    data = evaluate_agent(
        evaluation_agent,
        seeds=range(5),
        max_pieces=1000,
        verbose=False
    )
    
    online_model.train()
    
    best_result = (
        data["average_lines"],
        data["average_score"]
    )
    
    torch.save(
        online_model.state_dict(),
        best_checkpoint
    )

    best_score_result = (
    data["average_score"],
    data["average_lines"]
    )

    torch.save(
        online_model.state_dict(),
        best_score_checkpoint
    )

    print(
    f"[INITIAL EVALUATION] "
    f"Avg. lines={best_result[0]:.2f}, "
    f"Avg. score={best_result[1]:.2f}"
    )
    
    for episode in range(args.episodes):
    
        engine.reset(seed=1000 + episode)
        losses = []
    
        candidates = get_action_candidates(engine, feature_set=args.features)
    
        while not engine.game_over and engine.pieces_placed < 1000:
    
            action = agent.choose_action(
                engine, epsilon, candidates=candidates
            )
    
            transition, candidates = collect_transition_cached(
                engine,
                action,
                candidates,
                reward_mode=args.reward,
                shaping=args.shaping,
                gamma=gamma
            )
            replay_buffer.add(transition)
    
            total_steps += 1

            if len(replay_buffer) >= 256 and total_steps % 4 == 0:

                batch = replay_buffer.sample(64)

                loss = optimize_batch(
                    batch,
                    online_model,
                    target_model,
                    optimizer,
                    gamma=gamma,
                    **config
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

        if ((episode + 1) % evaluation_interval == 0 or episode + 1 == args.episodes):
        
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

            current_score = (
                data["average_score"],
                data["average_lines"]
            )

            if current_score > best_score_result:
                best_score_result = current_score
            
                torch.save(
                    online_model.state_dict(),
                    best_score_checkpoint
                )

                print("[CHECKPOINT] New best scoring model saved!")


    torch.save(
    online_model.state_dict(),
    final_checkpoint
    )


if __name__ == "__main__":
    main()