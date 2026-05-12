from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.env.gridworld_env import GridWorldEnv
from src.networks.dueling_q_network import DuelingQNetwork
from src.networks.q_network import QNetwork


ROOT = Path(__file__).parent
MODEL_FILES = {
    "Static Mode": ROOT / "models" / "static_basic_dqn.pt",
    "Player Mode": ROOT / "models" / "player_double_dueling_dqn.pt",
    "Random Mode": ROOT / "models" / "random_per_dqn.pt",
}
LOG_FILES = {
    "Static Mode": ROOT / "logs" / "static_training_log.csv",
    "Player Mode": ROOT / "logs" / "player_training_log.csv",
    "Random Mode": ROOT / "logs" / "random_training_log.csv",
}


st.set_page_config(page_title="HW3 DQN PyTorch", layout="wide")
PAGES = [
    "Project Overview",
    "Environment Modes",
    "DQN Mechanisms",
    "Training Results",
    "Model Inference Demo",
    "Analysis and Discussion",
]


def mode_key(label):
    return label.split()[0].lower()


@st.cache_resource
def load_model(path_str):
    path = Path(path_str)
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu")
    network_cls = DuelingQNetwork if checkpoint.get("network") == "DuelingQNetwork" else QNetwork
    model = network_cls(checkpoint["state_dim"], checkpoint["action_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def reset_demo_env(selected_mode):
    env = GridWorldEnv(mode=mode_key(selected_mode))
    state = env.reset()
    st.session_state.demo_env = env
    st.session_state.demo_state = state
    st.session_state.demo_reward = 0.0
    st.session_state.demo_done = False
    st.session_state.demo_last_action = None
    st.session_state.demo_info = {}


def agent_action(model, state):
    state_tensor = torch.as_tensor(np.expand_dims(state, axis=0), dtype=torch.float32)
    with torch.no_grad():
        q_values = model(state_tensor)
    return int(torch.argmax(q_values, dim=1).item())


def draw_grid(env):
    positions = env.get_positions()
    rows = []
    for r in range(env.grid_size):
        row = []
        for c in range(env.grid_size):
            pos = (r, c)
            if pos == positions["player"]:
                row.append("A")
            elif pos == positions["goal"]:
                row.append("G")
            elif pos == positions["pit"]:
                row.append("P")
            elif pos == positions["wall"]:
                row.append("W")
            else:
                row.append("")
        rows.append(row)
    st.dataframe(pd.DataFrame(rows, columns=[f"C{c}" for c in range(env.grid_size)]), use_container_width=True, hide_index=True)


def draw_named_line_chart(title, axis_description, data):
    st.subheader(title)
    st.caption(axis_description)
    st.line_chart(data)


st.title("Homework 3: DQN and its variants - PyTorch 2.3.1")

selected_page = st.sidebar.radio("主題選擇", PAGES)

if selected_page == "Project Overview":
    st.write(
        "This is a parallel PyTorch implementation of the DQN homework project. "
        "It keeps the same Static, Player, and Random modes, but replaces TensorFlow / tf.keras "
        "with PyTorch modules, autograd, optimizers, and `.pt` checkpoints."
    )

elif selected_page == "Environment Modes":
    st.subheader("Environment Mode Comparison")
    st.caption("This table compares how player/object placement changes across modes.")
    st.dataframe(
        pd.DataFrame([
            ["Static", "fixed at (0,3)", "fixed", "Easy", "debug and baseline"],
            ["Player", "random", "fixed", "Medium", "test generalization from different starts"],
            ["Random", "random", "random", "Hard", "robust policy learning"],
        ], columns=["Mode", "Player", "Goal/Pit/Wall", "Difficulty", "Purpose"]),
        use_container_width=True,
        hide_index=True,
    )

elif selected_page == "DQN Mechanisms":
    st.write("S1 Replay Buffer, S2 Target Network, S3 Double DQN, S4 Dueling DQN, S5 Prioritized Experience Replay.")
    st.subheader("Mechanisms Used by Mode")
    st.caption("This table lists which DQN mechanisms are enabled in each environment mode.")
    st.dataframe(
        pd.DataFrame([
            ["Static", "S1, S2"],
            ["Player", "S1, S2, S3, S4"],
            ["Random", "S1, S2, S3, S4, S5, stabilization tricks"],
        ], columns=["Mode", "Mechanisms"]),
        use_container_width=True,
        hide_index=True,
    )

elif selected_page == "Training Results":
    selected = st.selectbox("Select training log", list(LOG_FILES.keys()))
    log_path = LOG_FILES[selected]
    if log_path.exists():
        df = pd.read_csv(log_path)
        df["moving_average_reward"] = df["reward"].rolling(20, min_periods=1).mean()
        indexed_df = df.set_index("episode")
        draw_named_line_chart(
            f"{selected} Reward Curve",
            "X axis: training episode. Y axis: episode reward and 20-episode moving average reward.",
            indexed_df[["reward", "moving_average_reward"]],
        )
        for metric in ["loss", "epsilon", "td_error", "learning_rate"]:
            if metric in df:
                metric_labels = {
                    "loss": ("Loss Curve", "training loss"),
                    "epsilon": ("Epsilon Curve", "epsilon value used for exploration"),
                    "td_error": ("TD Error Curve", "temporal-difference error"),
                    "learning_rate": ("Learning Rate Curve", "optimizer learning rate"),
                }
                chart_name, y_axis = metric_labels[metric]
                draw_named_line_chart(
                    f"{selected} {chart_name}",
                    f"X axis: training episode. Y axis: {y_axis}.",
                    indexed_df[[metric]],
                )
    else:
        st.warning("Training log not found. Please train the model first.")

elif selected_page == "Model Inference Demo":
    selected_mode = st.selectbox("Inference mode", list(MODEL_FILES.keys()))
    model = load_model(str(MODEL_FILES[selected_mode]))
    if model is None:
        st.warning("Model file not found. Please train the model first.")

    if "demo_env" not in st.session_state:
        reset_demo_env(selected_mode)

    col1, col2, col3, col4 = st.columns(4)
    if col1.button("Reset environment"):
        reset_demo_env(selected_mode)
    if col2.button("Run one episode") and model is not None:
        reset_demo_env(selected_mode)
        while not st.session_state.demo_done:
            action = agent_action(model, st.session_state.demo_state)
            state, reward, done, info = st.session_state.demo_env.step(action)
            st.session_state.demo_state = state
            st.session_state.demo_reward += reward
            st.session_state.demo_done = done
            st.session_state.demo_last_action = GridWorldEnv.ACTION_NAMES[action]
            st.session_state.demo_info = info
    manual_action = col3.selectbox("Step action", GridWorldEnv.ACTION_NAMES)
    if col4.button("Apply step") and not st.session_state.demo_done:
        action = GridWorldEnv.ACTION_NAMES.index(manual_action)
        state, reward, done, info = st.session_state.demo_env.step(action)
        st.session_state.demo_state = state
        st.session_state.demo_reward += reward
        st.session_state.demo_done = done
        st.session_state.demo_last_action = manual_action
        st.session_state.demo_info = info

    if st.button("Let agent play one step") and model is not None and not st.session_state.demo_done:
        action = agent_action(model, st.session_state.demo_state)
        state, reward, done, info = st.session_state.demo_env.step(action)
        st.session_state.demo_state = state
        st.session_state.demo_reward += reward
        st.session_state.demo_done = done
        st.session_state.demo_last_action = GridWorldEnv.ACTION_NAMES[action]
        st.session_state.demo_info = info

    draw_grid(st.session_state.demo_env)
    st.write("Positions:", st.session_state.demo_env.get_positions())
    st.write("Last action:", st.session_state.demo_last_action)
    st.write("Episode reward:", round(st.session_state.demo_reward, 3))
    st.write("Done:", st.session_state.demo_done)
    st.write("Success:", st.session_state.demo_info.get("success", False))
    st.write("Failure:", st.session_state.demo_info.get("failure", False))

elif selected_page == "Analysis and Discussion":
    st.subheader("Static Mode")
    st.write("Static Mode is deterministic. Basic DQN with Replay Buffer and Target Network is enough for this baseline.")
    st.subheader("Player Mode")
    st.write("Player Mode randomizes the start position. Double DQN reduces Q-value overestimation and Dueling DQN separates V(s) and A(s,a).")
    st.subheader("Random Mode")
    st.write("Random Mode has the highest variance. PER focuses updates on high TD-error transitions while gradient clipping and learning rate scheduling improve stability.")
