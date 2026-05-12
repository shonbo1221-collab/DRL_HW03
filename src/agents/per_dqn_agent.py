import torch

from src.agents.dueling_dqn_agent import DuelingDQNAgent
from src.buffers.prioritized_replay_buffer import PrioritizedReplayBuffer


class PERDQNAgent(DuelingDQNAgent):
    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        learning_rate=1e-3,
        buffer_capacity=20000,
        batch_size=64,
        target_update_freq=100,
        per_alpha=0.6,
        per_beta=0.4,
        seed=None,
        gradient_clip_norm=10.0,
        device=None,
    ):
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            gamma=gamma,
            learning_rate=learning_rate,
            buffer_capacity=buffer_capacity,
            batch_size=batch_size,
            target_update_freq=target_update_freq,
            seed=seed,
            gradient_clip_norm=gradient_clip_norm,
            device=device,
        )
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_capacity,
            alpha=per_alpha,
            beta=per_beta,
            seed=seed,
        )

    def set_beta(self, beta):
        self.replay_buffer.set_beta(beta)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample(self.batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            best_actions = self.online_network(next_states).argmax(dim=1)
            target_next_q = self.target_network(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.gamma * (1.0 - dones) * target_next_q

        q_values = self.online_network(states)
        chosen_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        td_errors = targets - chosen_q
        loss = (weights * td_errors.pow(2)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.gradient_clip_norm)
        self.optimizer.step()

        self.replay_buffer.update_priorities(indices, td_errors.detach().abs().cpu().numpy())
        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.sync_target_network()

        return {"loss": float(loss.item()), "td_error": float(td_errors.abs().mean().item())}
