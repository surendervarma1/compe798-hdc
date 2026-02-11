import torch
import torch.nn as nn

class HDCProjector(nn.Module):
    """Random projection latent -> hypervector, then sign -> bipolar {-1,+1}."""
    def __init__(self, latent_dim: int, hdc_dim: int, seed: int = 1):
        super().__init__()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        W = torch.randn(hdc_dim, latent_dim, generator=gen)
        self.register_buffer("W", W)

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        hv = z @ self.W.t()          # [B, D]
        hv = torch.sign(hv)
        hv[hv == 0] = 1
        return hv