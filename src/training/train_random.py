from pathlib import Path

import torch

from src.agents.per_dqn_agent import PERDQNAgent
from src.env.gridworld_env import GridWorldEnv
from src.training.evaluate import evaluate_agent
from src.utils.logger import ensure_dir, save_training_log
from src.utils.plot_utils import plot_metric
from src.utils.schedules import BetaScheduler, EpsilonScheduler


def train_random(output_dir=".", episodes=1000, seed=23):
    root = Path(output_dir)
    for folder in ["models", "logs", "plots", "results"]:
        ensure_dir(root / folder)
    env = GridWorldEnv(mode="random", seed=seed, max_steps=50)
    agent = PERDQNAgent(env.state_dim, env.action_space_n, learning_rate=8e-4, batch_size=64, target_update_freq=100, gradient_clip_norm=10.0, seed=seed)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(agent.optimizer, gamma=0.96)
    epsilon_schedule = EpsilonScheduler(start=1.0, end=0.05, decay_episodes=int(episodes * 0.85))
    beta_schedule = BetaScheduler(start=0.4, end=1.0, anneal_episodes=episodes)
    logs = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        epsilon = epsilon_schedule.value(episode)
        beta = beta_schedule.value(episode)
        agent.set_beta(beta)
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
        if episode % 50 == 0:
            scheduler.step()
        logs.append({"episode": episode, "reward": total_reward, "loss": sum(losses) / len(losses) if losses else 0.0, "epsilon": epsilon, "beta": beta, "learning_rate": agent.optimizer.param_groups[0]["lr"], "steps": steps, "success": int(info.get("success", False)), "td_error": sum(td_errors) / len(td_errors) if td_errors else 0.0})
        if episode % 50 == 0:
            recent = logs[-50:]
            avg_reward = sum(row["reward"] for row in recent) / len(recent)
            avg_td = sum(row["td_error"] for row in recent) / len(recent)
            print(f"[random] episode={episode} avg_reward={avg_reward:.2f} epsilon={epsilon:.3f} beta={beta:.3f} td_error={avg_td:.4f}")

    agent.save(root / "models" / "random_per_dqn.pt")
    log_path = root / "logs" / "random_training_log.csv"
    save_training_log(logs, log_path)
    plot_metric(log_path, "reward", root / "plots" / "random_reward_curve.png", "Random Mode Reward")
    plot_metric(log_path, "loss", root / "plots" / "random_loss_curve.png", "Random Mode Loss")
    plot_metric(log_path, "epsilon", root / "plots" / "random_epsilon_curve.png", "Random Mode Epsilon")
    plot_metric(log_path, "td_error", root / "plots" / "random_td_error_curve.png", "Random Mode TD Error")
    evaluate_agent(agent, "random", output_path=root / "results" / "evaluation_random.json")
    return logs


if __name__ == "__main__":
    train_random()
