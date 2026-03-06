#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as T

from tools.ae_model import ConvAE
from tools.replay_buffers import LatentBuffer
from model_zoo import models as models_pkg

MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2470, 0.2435, 0.2616)

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    ok, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        ok += int((pred == y).sum().item())
        total += int(y.numel())
    return 100.0 * ok / max(1, total)

def main():
    print("="*60)
    print("STEP 3: Sequential Training + Balanced Latent Replay")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tfm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    train = CIFAR10(root="datasets/cifar10", train=True, download=True, transform=tfm)
    test  = CIFAR10(root="datasets/cifar10", train=False, download=True, transform=tfm)
    test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=0)

    # per-class loaders
    targets = torch.tensor(train.targets)
    class_idxs = [(targets == c).nonzero(as_tuple=True)[0].tolist() for c in range(10)]
    class_loaders = [
        DataLoader(torch.utils.data.Subset(train, class_idxs[c]),
                   batch_size=128, shuffle=True, num_workers=0)
        for c in range(10)
    ]

    latent_dim = 256
    ae_ckpt = f"results/ae_cifar10_L{latent_dim}.pt"
    assert os.path.exists(ae_ckpt), "Run: python -m tools.step2_test_ae"

    ae = ConvAE(in_ch=3, latent_dim=latent_dim).to(device)
    ae.load_state_dict(torch.load(ae_ckpt, map_location=device))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False
    print("[AE] Loaded + frozen:", ae_ckpt)

    # ResNet8 classifier
    model = models_pkg.ResNet8(input_channels=3, out_classes=10).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss()

    buffer = LatentBuffer(latent_dim=latent_dim)

    epochs_per_class = 10
    store_per_class = 500
    replay_bs = 128
    new_bs = 128

    for cls in range(10):
        print(f"\n--- Class {cls} ---")
        loader_new = class_loaders[cls]

        for ep in range(1, epochs_per_class + 1):
            model.train()
            running, steps = 0.0, 0

            for x_new, y_new in loader_new:
                x_new, y_new = x_new.to(device), y_new.to(device)

                x_rep, y_rep = buffer.sample(ae, replay_bs, device)

                if x_rep is not None:
                    x = torch.cat([x_new[:new_bs], x_rep], dim=0)
                    y = torch.cat([y_new[:new_bs], y_rep], dim=0)
                else:
                    x, y = x_new, y_new

                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()

                running += float(loss.item())
                steps += 1

            print(f"  ep {ep:02d}/{epochs_per_class} loss={running/max(1,steps):.4f}")

        stored = buffer.add_from_loader(ae, loader_new, n_samples=store_per_class, device=device)
        acc = eval_acc(model, test_loader, device)
        print(f"  stored={stored}  buffer_total={len(buffer)}  test_acc={acc:.2f}%")

    final = eval_acc(model, test_loader, device)
    print(f"\nFINAL: {final:.2f}")

if __name__ == "__main__":
    main()
