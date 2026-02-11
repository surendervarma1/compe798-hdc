import torch

class LatentReplayBuffer:
    def __init__(self, latent_dim: int, store_dtype=torch.float16):
        self.latent_dim = latent_dim
        self.store_dtype = store_dtype
        self.z = None
        self.y = None

    def __len__(self):
        return 0 if self.y is None else int(self.y.numel())

    @torch.no_grad()
    def add_latents(self, z, y):
        z = z.detach().to("cpu").to(self.store_dtype)
        y = y.detach().to("cpu").to(torch.long)
        if self.z is None:
            self.z, self.y = z, y
        else:
            self.z = torch.cat([self.z, z], 0)
            self.y = torch.cat([self.y, y], 0)

    @torch.no_grad()
    def add_from_loader(self, ae, loader, n_samples, device):
        ae.eval()
        added = 0
        for x, y in loader:
            if added >= n_samples:
                break
            x, y = x.to(device), y.to(device)
            z = ae.encode(x)
            take = min(n_samples - added, z.size(0))
            self.add_latents(z[:take], y[:take])
            added += take
        return added

    @torch.no_grad()
    def sample_decoded(self, ae, batch_size, device):
        if len(self) == 0:
            return None, None
        bs = min(batch_size, len(self))
        idx = torch.randint(0, len(self), (bs,), device="cpu")
        z = self.z[idx].to(device).to(torch.float32)
        y = self.y[idx].to(device)
        return ae.decode(z), y