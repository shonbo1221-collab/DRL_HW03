from pathlib import Path

from src.agents.basic_dqn_agent import BasicDQNAgent
from src.agents.double_dqn_agent import DoubleDQNAgent
from src.agents.dueling_dqn_agent import DuelingDQNAgent
from src.env.gridworld_env import GridWorldEnv
from src.training.evaluate import evaluate_agent
from src.utils.logger import ensure_dir, save_training_log
from src.utils.plot_utils import plot_comparison
from src.utils.schedules import EpsilonScheduler


def _train_one(agent_cls, name, episodes, seed, root):
    env = GridWorldEnv(mode="player", seed=seed)
    agent = agent_cls(env.state_dim, env.action_space_n, learning_rate=8e-4, batch_size=64, target_update_freq=75, seed=seed)
    epsilon_schedule = EpsilonScheduler(start=1.0, end=0.05, decay_episodes=int(episodes * 0.8))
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
    log_path = root / "logs" / f"player_{name}_training_log.csv"
    save_training_log(logs, log_path)
    return agent, log_path


def train_player(output_dir=".", episodes=600, seed=13):
    root = Path(output_dir)
    for folder in ["models", "logs", "plots", "results"]:
        ensure_dir(root / folder)
    trained = {}
    log_paths = []
    for offset, (name, cls) in enumerate({"basic": BasicDQNAgent, "double": DoubleDQNAgent, "dueling": DuelingDQNAgent}.items()):
        agent, log_path = _train_one(cls, name, episodes, seed + offset, root)
        trained[name] = agent
        log_paths.append(log_path)
    trained["dueling"].save(root / "models" / "player_double_dueling_dqn.pt")
    (root / "logs" / "player_training_log.csv").write_text((root / "logs" / "player_dueling_training_log.csv").read_text(encoding="utf-8"), encoding="utf-8")
    plot_comparison(log_paths, ["Basic DQN", "Double DQN", "Dueling DQN"], "reward", root / "plots" / "player_reward_comparison.png", "Player Mode Reward Comparison")
    plot_comparison(log_paths, ["Basic DQN", "Double DQN", "Dueling DQN"], "loss", root / "plots" / "player_loss_comparison.png", "Player Mode Loss Comparison")
    evaluate_agent(trained["dueling"], "player", output_path=root / "results" / "evaluation_player.json")
    return trained


if __name__ == "__main__":
    train_player()
