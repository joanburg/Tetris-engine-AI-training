def calculate_returns(rewards: list[float], gamma: float = 0.99) -> list[float]:
    returns = [0.0] * len(rewards)
    running_return = 0.0

    for t in reversed(range(len(rewards))):
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return

    return returns


rewards = [0, 0, 1, 0, 2]

returns = calculate_returns(rewards, gamma=0.9)

print(returns)
