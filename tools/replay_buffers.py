import torch

class LatentBuffer:
    
    def __init__(self, latent_dim: int, store_dtype=torch.float16):
        self.latent_dim = latent_dim
        self.store_dtype = store_dtype
        self.z = None
        self.y = None

    def __len__(self) -> int:
        return 0 if self.y is None else int(self.y.numel())

    @torch.no_grad()
    def add(self, z: torch.Tensor, y: torch.Tensor) -> None:
        z = z.detach().to("cpu").to(self.store_dtype)
        y = y.detach().to("cpu").to(torch.long)

        if self.z is None:
            self.z, self.y = z, y
        else:
            self.z = torch.cat([self.z, z], dim=0)
            self.y = torch.cat([self.y, y], dim=0)

    @torch.no_grad()
    def add_from_loader(self, ae, loader, n_samples: int, device) -> int:
        ae.eval()
        added = 0
        for x, y in loader:
            if added >= n_samples:
                break
            x = x.to(device)
            y = y.to(device)
            z = ae.encode(x)

            take = min(n_samples - added, z.size(0))
            self.add(z[:take], y[:take])
            added += take

        return added

    @torch.no_grad()
    def sample(self, ae, batch_size: int, device):
        if len(self) == 0:
            return None, None

        bs = min(batch_size, len(self))
        idx = torch.randint(0, len(self), (bs,), device="cpu")

        z = self.z[idx].to(device).to(torch.float32)
        y = self.y[idx].to(device)
        x_hat = ae.decode(z)

        return x_hat, y
