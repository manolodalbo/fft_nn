import torch
import torch.nn as nn
from src.layers import SpectralLayer
from src.config_loader import cfg
import torch.nn.functional as F


class FourierNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = SpectralLayer(in_size=(28, 28), out_size=(28, 28))
        self.s2 = SpectralLayer(in_size=(28, 28), out_size=(28, 28))
        self.s3 = SpectralLayer(in_size=(28, 28), out_size=(28, 28))
        self.l4 = nn.Linear(784, 10, True)
        self.dropout = nn.Dropout(p=cfg.model.dropout)

    def forward(self, x):
        x = self.s1(x)
        x = self.dropout(x)
        x = self.s2(x)
        x = self.dropout(x)
        x = self.s3(x)
        x = self.dropout(x)
        logits = self.l4(torch.flatten(x, start_dim=1))
        return torch.flatten(logits, start_dim=1)


class SimpleLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linearlayer = torch.nn.Linear(784, 10, True)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        logits = self.linearlayer(x)
        return torch.flatten(logits, start_dim=1)


class ThreeNonLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 480)
        self.l2 = nn.Linear(480, 120)
        self.l3 = nn.Linear(120, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = F.leaky_relu(self.l1(x))
        x = F.leaky_relu(self.l2(x))
        logits = self.l3(x)
        return logits
