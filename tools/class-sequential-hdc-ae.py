import os
import sys
import time
import argparse
import importlib

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.common import set_seed, ensure_dir, call_with_supported_args
from tools.ae import ConvAutoEncoder, train_ae
from tools.hdc import HDCProjector
from tools.eval_hdc import eval_hdc


def infer_img_shape(loader):
    x, _y = next(iter(loader))
    return int(x.size(1)), int(x.size(2)), int(x.size(3))


def get_dataset_module(name: str):
    return importlib.import_module(f"model_zoo.datasets.{name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10", "cifar100"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-ratio", type=float, default=0.8)

    p.add_argument("--buffer-size", type=int, default=256, help="samples per class used to build prototype")
    p.add_argument("--max-classes", type=int, default=0)

    p.add_argument("--ae-latent-dim", type=int, default=64)
    p.add_argument("--ae-epochs", type=int, default=5)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--ae-max-batches", type=int, default=0)

    p.add_argument("--hdc-dim", type=int, default=10000)
    p.add_argument("--checkpoint", default="results/ae_hdc_exp")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ds_meta = {"mnist": (1, 10), "cifar10": (3, 10), "cifar100": (3, 100)}
    in_ch, n_classes = ds_meta[args.dataset]
    run_classes = min(n_classes, args.max_classes) if args.max_classes else n_classes

    ds = get_dataset_module(args.dataset)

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
    _class_datasets, train_class_loaders = call_with_supported_args(
        ds.load_per_class,
        batch_size=args.batch_size,
        train=True,
        shuffle=True,
        cuda=torch.cuda.is_available(),
    )
    if isinstance(train_class_loaders, dict):
        train_class_loaders = [train_class_loaders[k] for k in sorted(train_class_loaders.keys())]

    _c, h, w = infer_img_shape(train_loader)

    # ----- AE load/train -----
    ae = ConvAutoEncoder(in_channels=in_ch, latent_dim=args.ae_latent_dim, img_hw=(h, w)).to(device)

    ae_path = f"{args.checkpoint}_ae.pt"
    ensure_dir(os.path.dirname(ae_path))

    if os.path.exists(ae_path):
        ae.load_state_dict(torch.load(ae_path, map_location=device))
        print("[AE] loaded:", ae_path)
    else:
        print("[AE] training...")
        t0 = time.time()
        train_ae(ae, train_loader, device, args.ae_epochs, args.ae_lr, args.ae_max_batches)
        print("[AE] minutes:", (time.time() - t0) / 60.0)
        torch.save(ae.state_dict(), ae_path)
        print("[AE] saved:", ae_path)

    ae.eval()
    for p0 in ae.parameters():
        p0.requires_grad = False

    # ----- HDC -----
    projector = HDCProjector(latent_dim=args.ae_latent_dim, hdc_dim=args.hdc_dim, seed=args.seed).to(device)
    prototypes = torch.zeros(n_classes, args.hdc_dim, device=device)

    print("\n=== Class-sequential AE+HDC ===")
    for cls in range(run_classes):
        print(f"\n- build prototype for class {cls}")
        seen = 0

        with torch.no_grad():
            for x, _y in train_class_loaders[cls]:
                x = x.to(device)
                z = ae.encode(x)
                hv = projector.encode(z)      # [B, D]
                prototypes[cls] += hv.sum(0)  # bundle

                seen += x.size(0)
                if seen >= args.buffer_size:
                    break

        print(f"  bundled {min(seen, args.buffer_size)} samples")

        per_class, overall = eval_hdc(prototypes, projector, ae, test_loader, n_classes, device)
        print(f"  test_acc={overall:.2f}%")

        proto_path = f"{args.checkpoint}_prototypes_class{cls}.pt"
        torch.save({"prototypes": prototypes.detach().cpu()}, proto_path)
        print("  saved:", proto_path)

    print("\nDone.")


if __name__ == "__main__":
    main()