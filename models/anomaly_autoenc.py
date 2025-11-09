import torch
import torch.nn as nn

class MelAutoencoder(nn.Module):
    """Simple autoencoder over mel frames for anomaly scoring."""
    def __init__(self, n_mels: int, bottleneck: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_mels, 256), nn.ReLU(),
            nn.Linear(256, bottleneck), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 256), nn.ReLU(),
            nn.Linear(256, n_mels)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
