import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Simple MLP for MNIST:
    28x28 -> flatten(784) -> 256 -> 256 -> 10
    """
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 10)

    def forward(self, x):
        # x shape: (batch_size, 1, 28, 28)
        x = x.view(x.size(0), -1)   # flatten -> (batch_size, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)             # logits
        return x
