#!/usr/bin/env python3
import os
import sys
import argparse
import importlib
import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.common import set_seed, ensure_dir, call_with_supported_args
from tools.ae import ConvAutoEncoder, train_ae


def infer_hw(loader):
    x, _ = next(iter(loader))
    return int(x.size(2)), int(x.size(3))


def get_dataset(name: str):
    return importlib.import_module(f"model_zoo.datasets.{name}")


def get_model_ctor(models_pkg, name: str):
    # accept both ResNet8 and resnet8 etc
    direct = getattr(models_pkg, name, None)
    if callable(direct):
        return direct

    aliases = {
        "lenet": "LeNet",
        "resnet8": "ResNet8",
        "resnet18": "ResNet18",
        "mobilenetv2": "MobileNetV2",
    }
    key = name.lower()
    alt = getattr(models_pkg, aliases.get(key, ""), None)
    if callable(alt):
        return alt

    raise ValueError(f"Unknown model '{name}'. Try: LeNet, ResNet8, ResNet18, MobileNetV2")


def build_model(ctor, in_ch, n_classes):
    
    for kwargs in (
        {"input_channels": in_ch, "out_classes": n_classes},
        {"in_channels": in_ch, "out_classes": n_classes},
        {"input_channels": in_ch, "num_classes": n_classes},
        {"in_channels": in_ch, "num_classes": n_classes},
        {"out_classes": n_classes},
        {"num_classes": n_classes},
        {},
    ):
        try:
            return ctor(**kwargs)
        except TypeError:
            pass
    return ctor()


# -------------------------
# Hadamard keys 
# -------------------------

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def kronecker_hadamard(n: int, row_index: int, device):

    if not _is_power_of_two(n):
        raise ValueError(f"latent_dim must be a power of two, got {n}")

    row = torch.ones(1, device=device)
    L = n.bit_length() - 1  # log2(n)


    for i in range(L):
        if (row_index >> i) & 1:
            row = torch.cat((row, -row), dim=0)
        else:
            row = torch.cat((row,  row), dim=0)

    return row  # shape [n], values ±1


def binding(hv_length: int, i: int, hv: torch.Tensor, device):
    key = kronecker_hadamard(hv_length, i, device)
    return key * hv


def unbinding(hv_length: int, i: int, hv: torch.Tensor, device):
    key = kronecker_hadamard(hv_length, i, device)
    return key * hv


# -------------------------
# HDC bundle buffer
# -------------------------

class HDCBundleBuffer:
    """
    Store bundled latents (each bundle = binding(z0,k0) + binding(z1,k1)).

    We only bundle samples from the *same class*.
    During replay we can unbind with k0 or k1; either way label is the same class.
    """
    def __init__(self, latent_dim: int, store_dtype=torch.float16):
        self.latent_dim = latent_dim
        self.store_dtype = store_dtype
        self.bundles = None  # [N, D] on CPU
        self.labels = None   # [N] on CPU

    def __len__(self):
        return 0 if self.labels is None else int(self.labels.numel())

    def _push(self, bundle_vec: torch.Tensor, label: int):
        b = bundle_vec.detach().to("cpu").to(self.store_dtype).view(1, -1)
        y = torch.tensor([label], dtype=torch.long)
        if self.bundles is None:
            self.bundles, self.labels = b, y
        else:
            self.bundles = torch.cat([self.bundles, b], dim=0)
            self.labels = torch.cat([self.labels, y], dim=0)

    @torch.no_grad()
    def add_class(self, ae, loader, label: int, n_samples: int, device):
        """
        Encode n_samples for this class, bundle them in pairs, store bundles.
        Returns how many samples were consumed.
        """
        ae.eval()

        zs = []
        taken = 0

        for x, _ in loader:
            if taken >= n_samples:
                break
            x = x.to(device)
            z = ae.encode(x)  # [B, D]
            keep = min(n_samples - taken, z.size(0))
            zs.append(z[:keep])
            taken += keep

        if not zs:
            return 0

        z_all = torch.cat(zs, dim=0)  # [N, D]
        D = z_all.size(1)

        # bundle pairs (0,1), (2,3), ...
        i = 0
        while i + 1 < z_all.size(0):
            z0 = z_all[i].view(-1)
            z1 = z_all[i + 1].view(-1)

            b0 = binding(D, 0, z0, device)
            b1 = binding(D, 1, z1, device)
            self._push(b0 + b1, label)

            i += 2

        return taken

    @torch.no_grad()
    def sample_decoded(self, ae, batch_size: int, device):
        """
        Sample bundles. For each bundle randomly pick key 0 or 1 and unbind.
        """
        if len(self) == 0:
            return None, None

        bs = min(batch_size, len(self))
        idx = torch.randint(0, len(self), (bs,), device="cpu")

        bundles = self.bundles[idx].to(device).to(torch.float32)  # [bs, D]
        labels = self.labels[idx].to(device)

        pick = torch.randint(0, 2, (bs,), device=device)  # 0 or 1

        # unbind each row with the chosen key
        D = bundles.size(1)
        z_hat = torch.empty_like(bundles)
        for j in range(bs):
            z_hat[j] = unbinding(D, int(pick[j].item()), bundles[j], device)

        x_hat = ae.decode(z_hat)
        return x_hat, labels


# -------------------------
# train / eval
# -------------------------

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return 100.0 * correct / max(1, total)


def train_one_class(model, class_loader, buffer, ae, device, epochs, lr, replay_bs):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    for ep in range(epochs):
        running = 0.0
        n = 0
        for x, y in class_loader:
            x, y = x.to(device), y.to(device)

            xr, yr = buffer.sample_decoded(ae, replay_bs, device) if replay_bs > 0 else (None, None)
            if xr is not None:
                x = torch.cat([x, xr], dim=0)
                y = torch.cat([y, yr], dim=0)

            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

            running += float(loss.item())
            n += 1

        print(f"    epoch {ep+1}/{epochs} loss={running/max(1,n):.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10", "cifar100"])
    p.add_argument("--model", default="ResNet8")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-ratio", type=float, default=0.8)

    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)

    p.add_argument("--buffer-size", type=int, default=64, help="raw samples per class to encode")
    p.add_argument("--replay-batch-size", type=int, default=64)

    p.add_argument("--ae-latent-dim", type=int, default=64)
    p.add_argument("--ae-epochs", type=int, default=5)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--ae-max-batches", type=int, default=0)

    p.add_argument("--checkpoint", default="results/ae_latent_replay_hdc")
    p.add_argument("--max-classes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ds_cfg = {"mnist": (1, 10), "cifar10": (3, 10), "cifar100": (3, 100)}
    in_ch, n_classes = ds_cfg[args.dataset]
    run_classes = min(n_classes, args.max_classes) if args.max_classes else n_classes

    if not _is_power_of_two(args.ae_latent_dim):
        raise ValueError("For Hadamard keys, --ae-latent-dim must be a power of two (64/128/256/...)")

    ds = get_dataset(args.dataset)

    train_loader, _val_loader = call_with_supported_args(
        ds.load_train_val_data,
        batch_size=args.batch_size,
        train_val_split=args.train_ratio,
        train_ratio=args.train_ratio,
        shuffle=True,
        cuda=torch.cuda.is_available(),
    )
    test_loader = call_with_supported_args(
        ds.load_test_data,
        batch_size=args.batch_size,
        shuffle=False,
        cuda=torch.cuda.is_available(),
    )
    _, class_loaders = call_with_supported_args(
        ds.load_per_class,
        batch_size=args.batch_size,
        train=True,
        shuffle=True,
        cuda=torch.cuda.is_available(),
    )
    if isinstance(class_loaders, dict):
        class_loaders = [class_loaders[k] for k in sorted(class_loaders.keys())]

    h, w = infer_hw(train_loader)

    # AE (train once, then freeze)
    ae = ConvAutoEncoder(in_channels=in_ch, latent_dim=args.ae_latent_dim, img_hw=(h, w)).to(device)
    ae_path = f"{args.checkpoint}_ae.pt"
    ensure_dir(os.path.dirname(ae_path))

    if os.path.exists(ae_path):
        ae.load_state_dict(torch.load(ae_path, map_location=device))
        print("[AE] loaded:", ae_path)
    else:
        print("[AE] training...")
        train_ae(ae, train_loader, device, epochs=args.ae_epochs, lr=args.ae_lr, max_batches=args.ae_max_batches)
        torch.save(ae.state_dict(), ae_path)
        print("[AE] saved:", ae_path)

    ae.eval()
    for p0 in ae.parameters():
        p0.requires_grad = False

    # classifier
    from model_zoo import models as models_pkg
    ctor = get_model_ctor(models_pkg, args.model)
    model = build_model(ctor, in_ch, n_classes).to(device)

    # bundle buffer
    buffer = HDCBundleBuffer(latent_dim=args.ae_latent_dim)

    print("\n=== Class-seq training with AE + Hadamard bind/bundle replay ===")
    for cls in range(run_classes):
        print(f"\n- class {cls}")

        train_one_class(
            model=model,
            class_loader=class_loaders[cls],
            buffer=buffer,
            ae=ae,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            replay_bs=args.replay_batch_size,
        )

        used = buffer.add_class(
            ae=ae,
            loader=class_loaders[cls],
            label=cls,
            n_samples=args.buffer_size,
            device=device,
        )

        acc = eval_acc(model, test_loader, device)
        print(f"  encoded={used}  bundles_total={len(buffer)}  test_acc={acc:.2f}")

    print("\nFinal TEST ACCURACY =", f"{eval_acc(model, test_loader, device):.2f}")


if __name__ == "__main__":
    main()
