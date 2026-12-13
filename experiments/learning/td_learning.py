def calculate_td_target(reward: float, next_values: list[float], terminated: bool, gamma: float = 0.99) -> float:
    if terminated:
        return reward
    
    y = reward + gamma * max(next_values)
    return y


print(calculate_td_target(
    reward=1,
    next_values=[2.0, 5.0, 3.0],
    terminated=False,
    gamma=0.9
))

print(calculate_td_target(
    reward=1,
    next_values=[],
    terminated=True,
    gamma=0.9
))

print(calculate_td_target(
    reward=0,
    next_values=[4.0, 7.0, 2.0],
    terminated=False,
    gamma=0.99
))