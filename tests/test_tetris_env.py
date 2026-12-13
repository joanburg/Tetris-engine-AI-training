from gymnasium.utils.env_checker import check_env

from environment.tetris_env import TetrisEnv


def test_gymnasium_environment():
    env = TetrisEnv()

    try:
        check_env(env, skip_render_check=True)

        observation, info = env.reset(seed=42)

        assert env.observation_space.contains(observation)

        action = env.action_space.sample(
            mask=info["action_mask"]
        )

        observation, reward, terminated, truncated, info = env.step(action)

        assert env.observation_space.contains(observation)
        assert info["pieces_placed"] == 1

    finally:
        env.close()