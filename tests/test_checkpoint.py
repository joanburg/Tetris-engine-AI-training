from pathlib import Path
import torch

from models.networks import AfterstateNetwork
from agents.neural_agent import NeuralAgent
from game.engine import TetrisEngine


def test_checkpoint(tmp_path):
    torch.manual_seed(42)
    
    original_model = AfterstateNetwork()
    original_model.eval()
    
    checkpoint = tmp_path / "model.pth"

    features = torch.tensor([
        [6, 1, 6, 0],
        [8, 0, 3, 1],
        [11, 1, 4, 0]
    ], dtype=torch.float32)
    
    torch.save(
        original_model.state_dict(),
        checkpoint
    )
    
    torch.manual_seed(123)
    
    loaded_model = AfterstateNetwork()
    
    loaded_model.load_state_dict(
    torch.load(
        checkpoint,
        weights_only=True,
        map_location="cpu"
    )
    )
    
    loaded_model.eval()
    
    with torch.no_grad():
       original_predictions = original_model(features)
       loaded_predictions = loaded_model(features) 
    
    
       torch.testing.assert_close(
          original_predictions,
          loaded_predictions
       )
    
    engine = TetrisEngine(seed=42)
    
    original_agent = NeuralAgent(original_model)
    loaded_agent = NeuralAgent(loaded_model)
    
    assert original_agent.choose_action(engine) == \
       loaded_agent.choose_action(engine)
    
    print("Checkpoint verification successful!")