import torch
import torch.nn.functional as F

from src.agents.basic_dqn_agent import BasicDQNAgent


class DoubleDQNAgent(BasicDQNAgent):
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
            best_actions = self.online_network(next_states).argmax(dim=1)
            target_next_q = self.target_network(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.gamma * (1.0 - dones) * target_next_q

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
