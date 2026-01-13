import torch.nn as nn


class fcnn(nn.Module):
    def __init__(self, hidden_size=64, input_size=18):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.BatchNorm1d1 = nn.BatchNorm1d(hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.BatchNorm1d2 = nn.BatchNorm1d(hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.BatchNorm1d3 = nn.BatchNorm1d(hidden_size)
        self.linear4 = nn.Linear(hidden_size, hidden_size)
        self.BatchNorm1d4 = nn.BatchNorm1d(hidden_size)
        self.linear5 = nn.Linear(hidden_size, 3)

    def forward(self, x):
        x = self.linear1(x)
        x = nn.ReLU()(x)
        x = self.linear2(x)
        x = nn.ReLU()(x)
        x = self.linear3(x)
        x = nn.ReLU()(x)
        x = self.linear4(x)
        x = nn.ReLU()(x)
        x = self.linear5(x)
        return x