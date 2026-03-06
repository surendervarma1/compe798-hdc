import os
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as T

from tools.common import set_seed, ensure_dir
from tools.ae_model import ConvAE, train_ae, recon_mse

MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2470, 0.2435, 0.2616)

def main():
    print("="*55)
    print("STEP 2: Autoencoder training (CIFAR-10)")
    print("="*55)

    set_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tfm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    train = CIFAR10(root="datasets/cifar10", train=True, download=True, transform=tfm)
    test  = CIFAR10(root="datasets/cifar10", train=False, download=True, transform=tfm)

    train_loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test, batch_size=256, shuffle=False, num_workers=0)

    latent_dim = 256
    ckpt = f"results/ae_cifar10_L{latent_dim}.pt"
    ensure_dir("results")

    ae = ConvAE(in_ch=3, latent_dim=latent_dim).to(device)

    if os.path.exists(ckpt):
        print("[AE] Loading:", ckpt)
        ae.load_state_dict(torch.load(ckpt, map_location=device))
    else:
        print("[AE] Training...")
        train_ae(ae, train_loader, device, epochs=20, lr=1e-3)
        torch.save(ae.state_dict(), ckpt)
        print("[AE] Saved:", ckpt)

    mse = recon_mse(ae, test_loader, device)
    print(f"[AE] Test recon MSE: {mse:.6f}")

    # quick shape sanity
    x, _ = next(iter(train_loader))
    x = x[:4].to(device)
    z = ae.encode(x)
    x_hat = ae.decode(z)
    print("Encode:", tuple(x.shape), "->", tuple(z.shape))
    print("Decode:", tuple(z.shape), "->", tuple(x_hat.shape))
    print("OK: AE works. Next: Step 3")

if __name__ == "__main__":
    main()
