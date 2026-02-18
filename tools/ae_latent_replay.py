import os, sys, time, argparse
import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.common import set_seed, ensure_dir, call_with_supported_args
from tools.ae import ConvAutoEncoder, train_ae
from tools.latent_buffer import LatentReplayBuffer

import importlib, inspect

def infer_img_shape(loader):
    x, _ = next(iter(loader))
    return int(x.size(1)), int(x.size(2)), int(x.size(3))

def get_dataset_module(name: str):
    return importlib.import_module(f"model_zoo.datasets.{name}")

def get_model_ctor(models_pkg, name: str):
    ctor = getattr(models_pkg, name, None)
    if callable(ctor):
        return ctor
    alias = {"lenet":"LeNet","resnet8":"ResNet8","resnet18":"ResNet18","mobilenetv2":"MobileNetV2"}
    ctor = getattr(models_pkg, alias.get(name, ""), None)
    if callable(ctor):
        return ctor
    raise ValueError(f"Model '{name}' not found/callable.")

def construct_model(ctor, input_channels, out_classes):
    for kwargs in [
        {"input_channels": input_channels, "out_classes": out_classes},
        {"in_channels": input_channels, "num_classes": out_classes},
        {"out_classes": out_classes},
        {"num_classes": out_classes},
        {},
    ]:
        try:
            return ctor(**kwargs)
        except TypeError:
            pass
    return ctor()

@torch.no_grad()
def eval_overall(model, loader, device):
    model.eval()
    correct, total = 0, 0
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
        total = 0.0
        n = 0
        for x, y in class_loader:
            x, y = x.to(device), y.to(device)

            xr, yr = buffer.sample_decoded(ae, replay_bs, device) if replay_bs > 0 else (None, None)
            if xr is not None:
                x = torch.cat([x, xr], 0)
                y = torch.cat([y, yr], 0)

            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

            total += float(loss.item())
            n += 1
        print(f"    epoch {ep+1}/{epochs} loss={total/max(1,n):.4f}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["mnist","cifar10","cifar100"])
    p.add_argument("--model", default="LeNet")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--buffer-size", type=int, default=64)
    p.add_argument("--replay-batch-size", type=int, default=64)
    p.add_argument("--ae-latent-dim", type=int, default=64)
    p.add_argument("--ae-epochs", type=int, default=5)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--ae-max-batches", type=int, default=0)
    p.add_argument("--checkpoint", default="results/ae_buffer_exp")
    p.add_argument("--max-classes", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ds_cfg = {"mnist":(1,10), "cifar10":(3,10), "cifar100":(3,100)}
    in_ch, n_classes = ds_cfg[args.dataset]
    run_classes = min(n_classes, args.max_classes) if args.max_classes else n_classes

    ds = get_dataset_module(args.dataset)
    train_loader, val_loader = call_with_supported_args(
        ds.load_train_val_data,
        batch_size=args.batch_size, train_val_split=args.train_ratio, train_ratio=args.train_ratio,
        shuffle=True, cuda=torch.cuda.is_available()
    )
    test_loader = call_with_supported_args(ds.load_test_data, batch_size=args.batch_size, shuffle=False, cuda=torch.cuda.is_available())
    _, train_class_loaders = call_with_supported_args(ds.load_per_class, batch_size=args.batch_size, train=True, shuffle=True, cuda=torch.cuda.is_available())
    if isinstance(train_class_loaders, dict):
        train_class_loaders = [train_class_loaders[k] for k in sorted(train_class_loaders.keys())]

    c, h, w = infer_img_shape(train_loader)
    ae = ConvAutoEncoder(in_channels=in_ch, latent_dim=args.ae_latent_dim, img_hw=(h, w)).to(device)

    ae_path = f"{args.checkpoint}_{args.dataset}_L{args.ae_latent_dim}_ae.pt"
    ensure_dir(os.path.dirname(ae_path))
    if os.path.exists(ae_path):
        ae.load_state_dict(torch.load(ae_path, map_location=device))
        print("[AE] loaded:", ae_path)
    else:
        print("[AE] training...")
        train_ae(ae, train_loader, device, args.ae_epochs, args.ae_lr, args.ae_max_batches)
        torch.save(ae.state_dict(), ae_path)
        print("[AE] saved:", ae_path)

    ae.eval()
    for p0 in ae.parameters():
        p0.requires_grad = False

    from model_zoo import models as models_pkg
    ctor = get_model_ctor(models_pkg, args.model)
    model = construct_model(ctor, in_ch, n_classes).to(device)
    buffer = LatentReplayBuffer(latent_dim=args.ae_latent_dim)

    for cls in range(run_classes):
        print(f"\n- class {cls}")
        train_one_class(model, train_class_loaders[cls], buffer, ae, device, args.epochs, args.lr, args.replay_batch_size)
        added = buffer.add_from_loader(ae, train_class_loaders[cls], args.buffer_size, device)
        print(f"  added {added}, buffer_total={len(buffer)}  test_acc={eval_overall(model, test_loader, device):.2f}")

if __name__ == "__main__":
    main()
