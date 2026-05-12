from pathlib import Path

from src.agents.basic_dqn_agent import BasicDQNAgent
from src.env.gridworld_env import GridWorldEnv
from src.training.evaluate import evaluate_agent
from src.utils.logger import ensure_dir, save_training_log
from src.utils.plot_utils import plot_metric
from src.utils.schedules import EpsilonScheduler


def train_static(output_dir=".", episodes=400, seed=7):
    root = Path(output_dir)
    for folder in ["models", "logs", "plots", "results"]:
        ensure_dir(root / folder)
    env = GridWorldEnv(mode="static", seed=seed)
    agent = BasicDQNAgent(env.state_dim, env.action_space_n, learning_rate=1e-3, batch_size=32, target_update_freq=50, seed=seed)
    epsilon_schedule = EpsilonScheduler(start=1.0, end=0.05, decay_episodes=int(episodes * 0.7))
    logs = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        epsilon = epsilon_schedule.value(episode)
        total_reward, losses, td_errors, steps = 0.0, [], [], 0
        done, info = False, {}
        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            train_info = agent.train_step()
            if train_info:
                losses.append(train_info["loss"])
                td_errors.append(train_info["td_error"])
            state = next_state
            total_reward += reward
            steps += 1
        logs.append({"episode": episode, "reward": total_reward, "loss": sum(losses) / len(losses) if losses else 0.0, "epsilon": epsilon, "steps": steps, "success": int(info.get("success", False)), "td_error": sum(td_errors) / len(td_errors) if td_errors else 0.0})

    agent.save(root / "models" / "static_basic_dqn.pt")
    log_path = root / "logs" / "static_training_log.csv"
    save_training_log(logs, log_path)
    plot_metric(log_path, "reward", root / "plots" / "static_reward_curve.png", "Static Mode Reward")
    plot_metric(log_path, "loss", root / "plots" / "static_loss_curve.png", "Static Mode Loss")
    evaluate_agent(agent, "static", output_path=root / "results" / "evaluation_static.json")
    return logs


if __name__ == "__main__":
    train_static()
