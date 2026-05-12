import torch
from torch import nn


class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_units=(128, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for units in hidden_units:
            layers.append(nn.Linear(in_dim, units))
            layers.append(nn.ReLU())
            in_dim = units
        self.feature = nn.Sequential(*layers)
        self.value = nn.Linear(in_dim, 1)
        self.advantage = nn.Linear(in_dim, action_dim)

    def forward(self, x):
        features = self.feature(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
