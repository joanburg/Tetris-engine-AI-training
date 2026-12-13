import torch
import numpy as np

from models.networks import AfterstateNetwork
from training.replay_buffer import Transition
from training.trainer import calculate_target


def test_target_network():
    torch.manual_seed(42)
    
    online_model = AfterstateNetwork()
    target_model = AfterstateNetwork()
    
    target_model.load_state_dict(online_model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)
    
    transition = Transition(
        features=np.array([12, 1, 5, 1], dtype=np.float32),
        reward=1.0,
        next_features=np.array([
            [16, 1, 7, 0],
            [16, 1, 4, 0],
            [6, 1, 3, 1]
        ], dtype=np.float32),
        terminated=False
    )
    
    print("Non-terminal target:",
          calculate_target(transition, target_model))
    
    terminal_transition = Transition(
        features=transition.features,
        reward=1.0,
        next_features=np.empty((0, 4), dtype=np.float32),
        terminated=True
    )
    
    assert calculate_target(terminal_transition, target_model) == 1.0
    
    print("Terminal target verification successful!")