import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvAE(nn.Module):
    
    def __init__(self, in_ch: int = 3, latent_dim: int = 256):
        super().__init__()
        self.in_ch = in_ch
        self.latent_dim = latent_dim
        
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(True),
        )
        self.enc_fc = nn.Linear(128 * 4 * 4, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 128 * 4 * 4)

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32, in_ch, 4, 2, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x).view(x.size(0), -1)
        return self.enc_fc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(z.size(0), 128, 4, 4)
        return self.dec(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))



