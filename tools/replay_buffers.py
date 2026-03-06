import torch


class LatentBuffer:

    def __init__(self, latent_dim: int, store_dtype: torch.dtype = torch.float16):
        self.latent_dim = latent_dim
        self.store_dtype = store_dtype
        self.z_cpu = None 
        self.y_cpu = None  

    def __len__(self) -> int:
        return 0 if self.y_cpu is None else int(self.y_cpu.numel())

    @torch.no_grad()
    def add(self, z: torch.Tensor, y: torch.Tensor) -> None:
        z = z.detach().to("cpu").to(self.store_dtype)
        y = y.detach().to("cpu").to(torch.long)

        if self.z_cpu is None:
            self.z_cpu = z
            self.y_cpu = y
        else:
            self.z_cpu = torch.cat([self.z_cpu, z], dim=0)
            self.y_cpu = torch.cat([self.y_cpu, y], dim=0)

    @torch.no_grad()
    def add_from_loader(self, ae, loader, n_samples: int, device: torch.device) -> int:
        """
        Encode up to n_samples from loader and store (z,y).
        Returns the number of samples stored.
        """
        ae.eval()
        added = 0

        for x, y in loader:
            if added >= n_samples:
                break

            x = x.to(device)
            y = y.to(device)

            z = ae.encode(x)  # [B, latent_dim]
            take = min(n_samples - added, z.size(0))

            self.add(z[:take], y[:take])
            added += take

        return added

    @torch.no_grad()
    def sample(self, ae, batch_size: int, device: torch.device):
        """
        Sample random items from buffer and decode them into images.
        Returns (x_replay, y_replay). If empty: (None, None).
        """
        n = len(self)
        if n == 0:
            return None, None

        bs = min(batch_size, n)
        idx = torch.randint(0, n, (bs,), device="cpu")

        z = self.z_cpu[idx].to(device).to(torch.float32)  # decode in fp32
        y = self.y_cpu[idx].to(device)

        x_hat = ae.decode(z)
        return x_hat, y
