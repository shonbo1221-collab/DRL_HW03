import numpy as np
import torch
import torch.nn.functional as F

from src.buffers.replay_buffer import ReplayBuffer
from src.networks.q_network import QNetwork


class BasicDQNAgent:
    network_cls = QNetwork

    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        learning_rate=1e-3,
        buffer_capacity=10000,
        batch_size=64,
        target_update_freq=100,
        seed=None,
        gradient_clip_norm=None,
        device=None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.gradient_clip_norm = gradient_clip_norm
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.train_steps = 0
        self.rng = np.random.default_rng(seed)

        self.online_network = self.network_cls(state_dim, action_dim).to(self.device)
        self.target_network = self.network_cls(state_dim, action_dim).to(self.device)
        self.sync_target_network()
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)

    def select_action(self, state, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.action_dim))
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1).values
            targets = rewards + self.gamma * (1.0 - dones) * next_q

        q_values = self.online_network(states)
        chosen_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        td_errors = targets - chosen_q
        loss = F.mse_loss(chosen_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.gradient_clip_norm)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.sync_target_network()

        return {"loss": float(loss.item()), "td_error": float(td_errors.abs().mean().item())}

    def sync_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def save(self, path):
        torch.save(
            {
                "state_dict": self.online_network.state_dict(),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "network": self.online_network.__class__.__name__,
            },
            path,
        )
