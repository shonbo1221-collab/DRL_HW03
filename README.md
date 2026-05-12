# Homework 3: DQN and its variants - PyTorch 2.3.1

This is a parallel PyTorch version of the Homework 3 DQN project. It keeps the same GridWorld environment, staged DQN design, logging, plotting, evaluation, and Streamlit demo, but replaces TensorFlow / tf.keras with PyTorch `2.3.1`.

Important: if your official homework requires TensorFlow / tf.keras, submit the TensorFlow version. Use this PyTorch version as a parallel implementation, comparison project, or local development version.

## Environment Modes

| Mode | Player | Goal | Pit | Wall | Difficulty | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| Static | fixed at `(0,3)` | `(0,0)` | `(0,1)` | `(1,1)` | Easy | debug and baseline |
| Player | random | `(0,0)` | `(0,1)` | `(1,1)` | Medium | test generalization from different starts |
| Random | random | random | random | random | Hard | robust policy learning |

## DQN Stages

- Static Mode: Basic DQN, Replay Buffer, Target Network.
- Player Mode: Basic DQN vs Double DQN vs Dueling DQN.
- Random Mode: Double + Dueling + Prioritized Experience Replay and stabilization tricks.

## Project Structure

```text
HW3_DQN_pytorch/
├── app.py
├── README.md
├── requirements.txt
├── notebooks/
│   └── HW3_DQN_Training_Colab_PyTorch.ipynb
├── src/
│   ├── env/gridworld_env.py
│   ├── agents/
│   ├── networks/
│   ├── buffers/
│   ├── training/
│   └── utils/
├── models/
├── logs/
├── plots/
└── results/
```

## Installation

```bash
pip install -r requirements.txt
```

For CUDA-specific installs, use the official PyTorch installation command that matches your CUDA runtime, then install the remaining packages.

## Training

Run from the project root:

```bash
python -m src.training.train_static
python -m src.training.train_player
python -m src.training.train_random
```

Outputs:

- `models/static_basic_dqn.pt`
- `models/player_double_dueling_dqn.pt`
- `models/random_per_dqn.pt`
- `logs/*.csv`
- `plots/*.png`
- `results/*.json`

## Streamlit Demo

```bash
streamlit run app.py
```

The app shows project overview, environment modes, mechanisms, training curves, and a simple inference demo. If checkpoints are missing, train the models first.

## Notes

This version uses:

- `torch.nn.Module` networks
- `loss.backward()`
- `optimizer.step()`
- target network synchronization through `load_state_dict`
- `.pt` checkpoints
- PER weighted TD loss for Random Mode
