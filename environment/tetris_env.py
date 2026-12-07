import gymnasium as gym
from gymnasium import spaces
import numpy as np

from game.engine import TetrisEngine


class TetrisEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        rows: int = 20,
        cols: int = 10,
        max_steps: int = 10000
    ):
        super().__init__()

        self.engine = TetrisEngine(rows, cols)

        self.rows = rows
        self.cols = cols
        self.max_steps = max_steps
        self._elapsed_steps = 0
        self._episode_done = True

        self.action_space = spaces.Discrete(4 * cols)

        self.observation_space = spaces.Dict({
            "board": spaces.MultiBinary((rows, cols)),
            "current_piece": spaces.Discrete(7)
        })

    def _get_obs(self) -> dict:
        return {
            "board": (self.engine.board._grid != 0).astype(np.int8),
            "current_piece": self.engine.current_piece.value - 1
        }

    def _get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=np.int8)
    
        for rotation, col in self.engine.get_legal_actions():
            action = rotation * self.cols + col
            mask[action] = 1
    
        return mask

    def _get_info(self) -> dict:
        return {
            "score": self.engine.score,
            "lines_cleared": self.engine.lines_cleared,
            "pieces_placed": self.engine.pieces_placed,
            "action_mask": self._get_action_mask()
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
    
        if seed is None:
            engine_seed = int(self.np_random.integers(0, 2**32))
        else:
            engine_seed = seed
    
        self.engine.reset(seed=engine_seed)
    
        self._elapsed_steps = 0
        self._episode_done = self.engine.game_over
    
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        if self._episode_done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        rotation, col = divmod(action, self.cols)

        self._elapsed_steps += 1

        if (rotation, col) not in self.engine.get_legal_actions():
            reward = -1.0
        else:
            reward = float(self.engine.step(rotation, col))

        terminated = self.engine.game_over
        truncated = self._elapsed_steps >= self.max_steps
        self._episode_done = terminated or truncated
    
        return (self._get_obs(), reward, terminated, truncated, self._get_info())