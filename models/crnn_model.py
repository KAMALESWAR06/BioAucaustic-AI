import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCRNN(nn.Module):
    """A tiny CNN for mel-spectrogram inputs.
    Input: (B, 1, n_mels, T) -> Output logits (B, n_classes)
    """
    def __init__(self, n_mels: int, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d((2, 2))
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.dropout = nn.Dropout(0.25)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout(x)
        x = x.mean(dim=[2, 3])  # global average pool over (mel, time)
        return self.fc(x)

def build_model(n_mels: int, n_classes: int) -> nn.Module:
    return SmallCRNN(n_mels=n_mels, n_classes=n_classes)
