"""La rete neurale di NetSense."""
from torch import nn


class NetSenseMLP(nn.Module):
    def __init__(self, n_features, n_classes=5):
        super().__init__()
        self.hidden1 = nn.Linear(n_features, 64)
        self.hidden2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, n_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.dropout(self.relu(self.hidden1(x)))
        x = self.dropout(self.relu(self.hidden2(x)))
        return self.output(x)  # 5 punteggi grezzi (logit), uno per classe
    