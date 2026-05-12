# Homework 3: DQN and Its Variants - PyTorch 2.3.1

這是 HW3 DQN 專案的 PyTorch 版本，保留原本 GridWorld、三種環境模式、訓練紀錄、圖表分析與 Streamlit 展示頁，並將模型實作改為 PyTorch `2.3.1`。

> 如果正式作業要求 TensorFlow / tf.keras，請以 TensorFlow 版本繳交；此版本可作為 PyTorch 對照實作、模型比較與展示用途。

## Demo

線上展示：<https://drlhw03-xmop3kzcf4fjmwgattcjxf.streamlit.app/>

Streamlit demo 主要用來瀏覽專案架構、環境模式、DQN 機制、訓練曲線與分析說明。Web UI 不執行 PyTorch checkpoint inference，因此可使用較輕量的 web requirements 部署。

## Project Highlights

- 使用 PyTorch `torch.nn.Module` 建立 Q-Network 與 Dueling Q-Network。
- 完成 Basic DQN、Double DQN、Dueling DQN 與 Prioritized Experience Replay。
- 針對 Static、Player、Random 三種 GridWorld 模式設計不同訓練難度。
- 產出 CSV logs、PNG plots、JSON evaluation results 與 `.pt` checkpoints。
- 提供 Streamlit viewer，方便用圖表方式呈現訓練結果與方法比較。

## Environment Modes

| Mode | Player | Goal | Pit | Wall | Difficulty | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| Static | fixed at `(0,3)` | `(0,0)` | `(0,1)` | `(1,1)` | Easy | debug and baseline |
| Player | random | `(0,0)` | `(0,1)` | `(1,1)` | Medium | test generalization from different starts |
| Random | random | random | random | random | Hard | robust policy learning |

三種模式由簡到難逐步增加狀態分布的變化。Static mode 用來確認 DQN pipeline 是否能正常學習；Player mode 測試不同起點下的泛化能力；Random mode 則讓 goal、pit、wall 與 player 都隨機化，最能觀察方法穩定性。

## DQN Stages

| Stage | Technique | Used In | Main Idea |
| --- | --- | --- | --- |
| S1 | Replay Buffer | all modes | 打散連續樣本相關性，提升訓練穩定度 |
| S2 | Target Network | all modes | 使用延遲更新的 target model 降低 bootstrapping 震盪 |
| S3 | Double DQN | Player, Random | 分離 action selection 與 value evaluation，減少 Q-value overestimation |
| S4 | Dueling DQN | Player, Random | 將狀態價值 `V(s)` 與優勢函數 `A(s,a)` 分開估計 |
| S5 | Prioritized Experience Replay | Random | 優先抽樣 TD error 較高的 transition，加速困難樣本學習 |

## Training Results

### Static Mode

Static mode 是固定版 GridWorld，適合檢查 Basic DQN、Replay Buffer 與 Target Network 的基礎訓練流程。

![Static reward curve](plots/static_reward_curve.png)

![Static loss curve](plots/static_loss_curve.png)

### Player Mode

Player mode 將起點隨機化，這裡比較 Basic DQN、Double DQN 與 Dueling DQN。從圖表可以觀察不同 DQN 變體在 reward 與 loss 上的收斂差異。

![Player reward comparison](plots/player_reward_comparison.png)

![Player loss comparison](plots/player_loss_comparison.png)

### Random Mode

Random mode 是最困難的設定，player、goal、pit、wall 都會改變。此階段使用 Double DQN、Dueling DQN、PER、epsilon decay、learning-rate scheduling 與 gradient clipping 等穩定化技巧。

![Random reward curve](plots/random_reward_curve.png)

![Random loss curve](plots/random_loss_curve.png)

![Random epsilon curve](plots/random_epsilon_curve.png)

![Random TD error curve](plots/random_td_error_curve.png)

## Evaluation Summary

| Mode | Episodes | Average Reward | Success Rate | Average Steps |
| --- | ---: | ---: | ---: | ---: |
| Static | 30 | -4.90 | 0.00% | 40.00 |
| Player | 30 | 9.66 | 100.00% | 4.43 |
| Random | 30 | -7.82 | 3.33% | 38.70 |

目前結果顯示 Player mode 的 policy 已能穩定抵達目標；Random mode 因環境配置完全隨機，仍然是主要挑戰，也最適合用來比較 PER 與穩定化技巧是否有效。

## Project Structure

```text
HW3_DQN_pytorch/
|-- app.py
|-- README.md
|-- requirements.txt
|-- requirements-web.txt
|-- notebooks/
|   `-- HW3_DQN_Training_Colab_PyTorch.ipynb
|-- src/
|   |-- env/
|   |   `-- gridworld_env.py
|   |-- agents/
|   |   |-- basic_dqn_agent.py
|   |   |-- double_dqn_agent.py
|   |   |-- dueling_dqn_agent.py
|   |   `-- per_dqn_agent.py
|   |-- networks/
|   |   |-- q_network.py
|   |   `-- dueling_q_network.py
|   |-- buffers/
|   |   |-- replay_buffer.py
|   |   `-- prioritized_replay_buffer.py
|   |-- training/
|   |   |-- train_static.py
|   |   |-- train_player.py
|   |   |-- train_random.py
|   |   `-- evaluate.py
|   `-- utils/
|       |-- logger.py
|       |-- plot_utils.py
|       `-- schedules.py
|-- models/
|-- logs/
|-- plots/
`-- results/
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

## Streamlit Demo Locally

For the web UI only:

```bash
pip install -r requirements-web.txt
streamlit run app.py
```

For full training and evaluation dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Implementation Notes

- Networks are implemented with `torch.nn.Module`.
- Training uses `loss.backward()` and `optimizer.step()`.
- Target networks are synchronized through `load_state_dict`.
- Checkpoints are saved as `.pt` files.
- Random mode uses PER weighted TD loss and additional stabilization tricks.
