import numpy as np


class PrioritizedReplayBuffer:
    def __init__(self, capacity=10000, alpha=0.6, beta=0.4, priority_epsilon=1e-5, seed=None):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.priority_epsilon = priority_epsilon
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, done):
        max_priority = self.priorities.max() if self.buffer else 1.0
        transition = (state, action, reward, next_state, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        valid_priorities = self.priorities[: len(self.buffer)]
        scaled = valid_priorities ** self.alpha
        probabilities = scaled / scaled.sum()
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False, p=probabilities)
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights = weights / weights.max()
        return (
            states.astype(np.float32),
            actions.astype(np.int64),
            rewards.astype(np.float32),
            next_states.astype(np.float32),
            dones.astype(np.float32),
            indices.astype(np.int64),
            weights.astype(np.float32),
        )

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(float(td_error)) + self.priority_epsilon

    def set_beta(self, beta):
        self.beta = beta

    def __len__(self):
        return len(self.buffer)
