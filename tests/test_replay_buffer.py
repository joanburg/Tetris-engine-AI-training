import numpy as np

from training.replay_buffer import ReplayBuffer, Transition


def test_replay_buffer():
    buffer = ReplayBuffer(capacity=3, seed=42)

    for i in range(4):
        transition = Transition(
            features=np.array(
                [10, 0, 4, i], dtype=np.float32
            ),
            reward=float(i),
            next_features=np.array([
                [14, 0, 5, 0],
                [14, 0, 3, 0]
            ], dtype=np.float32),
            terminated=False
        )

        buffer.add(transition)

    batch = buffer.sample(3)

    assert len(buffer) == 3
    assert sorted(t.reward for t in batch) == [1.0, 2.0, 3.0]