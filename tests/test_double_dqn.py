import math
import torch
import numpy as np

from training.replay_buffer import Transition
from training.trainer import calculate_target, calculate_double_target


class DummyModel(torch.nn.Module):
    def __init__(self, column):
        super().__init__()
        self.column = column

    def forward(self, x):
        return x[:, self.column]

def test_double_dqn():
    online_model = DummyModel(0)
    target_model = DummyModel(1)
    
    transition = Transition(
        features=np.zeros(4, dtype=np.float32),
        reward=1.0,
        next_features=np.array([
            [2, 8, 0, 0],
            [5, 3, 0, 0],
            [3, 4, 0, 0]
        ], dtype=np.float32),
        terminated=False
    )
    
    dqn = calculate_target(
        transition, target_model, gamma=0.9
    )
    
    ddqn = calculate_double_target(
        transition, online_model, target_model, gamma=0.9
    )
    
    print("DQN target:", dqn)
    print("Double DQN target:", ddqn)
    
    assert math.isclose(dqn, 8.2)
    assert math.isclose(ddqn, 3.7)
    
    print("Double DQN verification successful!")