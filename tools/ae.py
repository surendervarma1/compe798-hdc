import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvAutoEncoder(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int, img_hw):
        super().__init__()
        self.img_hw = img_hw

        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(True),
        )
        self.enc_fc = nn.Linear(128 * 4 * 4, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32, in_channels, 4, 2, 1),
        )

    def encode(self, x):
        h = self.enc(x).view(x.size(0), -1)
        return self.enc_fc(h)

    def decode(self, z):
        h = self.dec_fc(z).view(z.size(0), 128, 4, 4)
        x = self.dec(h)
        if x.shape[-2:] != self.img_hw:
            x = F.interpolate(x, size=self.img_hw, mode="bilinear", align_corners=False)
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


def train_ae(ae, loader, device, epochs=5, lr=1e-3, max_batches=0):
    ae.train()
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        total, n = 0.0, 0
        for bi, (x, _) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            x = x.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(ae(x), x)
            loss.backward()
            opt.step()
            total += float(loss.item())
            n += 1
        print(f"[AE] epoch {ep+1}/{epochs} recon_loss={total/max(1,n):.6f}")