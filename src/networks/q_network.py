import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_units=(128, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for units in hidden_units:
            layers.append(nn.Linear(in_dim, units))
            layers.append(nn.ReLU())
            in_dim = units
        layers.append(nn.Linear(in_dim, action_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
