import numpy as np

from src.env.gridworld_env import GridWorldEnv
from src.utils.logger import save_json


def evaluate_agent(agent, mode, episodes=30, max_steps=40, output_path=None, seed=123):
    env = GridWorldEnv(mode=mode, max_steps=max_steps, seed=seed)
    rewards = []
    successes = 0
    steps_list = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        steps = 0
        info = {}
        while not done and steps < max_steps:
            action = agent.select_action(state, epsilon=0.0)
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1
        rewards.append(total_reward)
        steps_list.append(steps)
        successes += int(info.get("success", False))

    result = {
        "mode": mode,
        "episodes": episodes,
        "average_reward": float(np.mean(rewards)),
        "success_rate": float(successes / episodes),
        "average_steps": float(np.mean(steps_list)),
    }
    if output_path:
        save_json(result, output_path)
    return result
