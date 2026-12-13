import numpy as np
import torch

from models.networks import AfterstateNetwork
from training.replay_buffer import Transition
from training.trainer import (
    calculate_target,
    calculate_double_target,
    calculate_batch_targets,
)


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    online_model = AfterstateNetwork()
    target_model = AfterstateNetwork()

    online_model.eval()
    target_model.eval()

    batch = []

    for size in [34, 17, 0, 9, 1, 0, 26]:
        batch.append(
            Transition(
                features=rng.random(
                    4, dtype=np.float32
                ),
                reward=float(rng.integers(0, 5)),
                next_features=rng.random(
                    (size, 4), dtype=np.float32
                ),
                terminated=(size == 0)
            )
        )

    terminal_batch = [
        t for t in batch if t.terminated
    ]

    single_candidate_batch = [
    t for t in batch if t.next_features.shape[0] == 1
    ]

    for test_batch in [batch, terminal_batch, single_candidate_batch]:
        for double_dqn in [False, True]:

            if double_dqn:
                expected = torch.tensor([
                    calculate_double_target(
                        t, online_model, target_model
                    )
                    for t in test_batch
                ])
            else:
                expected = torch.tensor([
                    calculate_target(t, target_model)
                    for t in test_batch
                ])

            actual = calculate_batch_targets(
                test_batch,
                online_model,
                target_model,
                double_dqn=double_dqn
            )

            torch.testing.assert_close(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-5
            )

            assert not actual.requires_grad

    print("All batched target comparisons passed!")


if __name__ == "__main__":
    main()