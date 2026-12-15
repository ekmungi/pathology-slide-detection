"""A small stand-in network for the template's tests of checks.py; it is no model of this project.

checks.py comes from the project template, and its tests train a tiny network on random 28 by 28 pictures. This
project's own network is far larger and takes 256-pixel crops, so the tests use this one.

Reads: nothing.
Writes or returns: a new, untrained network that gives ten scores per picture.
Used by: tests/test_checks.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Three linear layers on flattened pictures; about 235 thousand weights."""

    def __init__(self, hidden=256):
        """Creates the layers; `hidden` is the width of the first one."""
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.fc2 = nn.Linear(hidden, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        """Returns ten scores for each picture of the batch x."""
        x = F.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc3(F.relu(self.fc2(x)))
