import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from model_zoo import models


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def size_mb(n_params, dtype_bytes=4):
    return (n_params * dtype_bytes) / (1024 * 1024)


def print_layer_breakdown(model, name):
    print("\n{} - layer breakdown:".format(name))
    print("  {:<45} {:>12} {:>10}".format("Layer", "Params", "KB"))
    print("  " + "-" * 70)
    for layer_name, param in model.named_parameters():
        n = param.numel()
        kb = (n * 4) / 1024
        print("  {:<45} {:>12,} {:>9.2f}".format(layer_name, n, kb))


def main():
    print("=" * 72)
    print("  Model size report")
    print("=" * 72)

    configs = [
        ("LeNet (MNIST)", models.LeNet(input_channels=1, out_classes=10)),
        ("LeNet (CIFAR-10)", models.LeNet(input_channels=3, out_classes=10)),
        ("ResNet8 (MNIST)", models.ResNet8(input_channels=1, out_classes=10)),
        ("ResNet8 (CIFAR-10)", models.ResNet8(input_channels=3, out_classes=10)),
        ("ConvAE (MNIST, latent=256)", models.ConvAE(in_ch=1, latent_dim=256)),
        ("ConvAE (CIFAR-10, latent=256)", models.ConvAE(in_ch=3, latent_dim=256)),
        ("ConvAE (MNIST, latent=1024)", models.ConvAE(in_ch=1, latent_dim=1024)),
        ("ConvAE (CIFAR-10, latent=1024)", models.ConvAE(in_ch=3, latent_dim=1024)),
    ]

    print("\n{:<38} {:>12} {:>10} {:>10}".format(
        "Model", "Params", "MB (fp32)", "MB (fp16)"))
    print("-" * 72)

    for name, model in configs:
        total, trainable = count_params(model)
        mb32 = size_mb(total, 4)
        mb16 = size_mb(total, 2)
        print("{:<38} {:>12,} {:>9.4f} {:>9.4f}".format(name, total, mb32, mb16))

    print("\n")

    for name, model in configs:
        print_layer_breakdown(model, name)
        total, _ = count_params(model)
        print("  {:<45} {:>12,} {:>9.2f}".format(
            "TOTAL", total, (total * 4) / 1024))
        print()

    print("\n" + "=" * 72)
    print("  Pipeline overhead")
    print("=" * 72)

    combos = [
        ("MNIST:  LeNet + ConvAE(256)", 1, 256),
        ("MNIST:  LeNet + ConvAE(1024)", 1, 1024),
        ("CIFAR:  ResNet8 + ConvAE(256)", 3, 256),
        ("CIFAR:  ResNet8 + ConvAE(1024)", 3, 1024),
    ]

    for label, ch, ldim in combos:
        if ch == 1:
            cnn = models.LeNet(input_channels=ch, out_classes=10)
        else:
            cnn = models.ResNet8(input_channels=ch, out_classes=10)
        ae = models.ConvAE(in_ch=ch, latent_dim=ldim)

        cnn_p, _ = count_params(cnn)
        ae_p, _ = count_params(ae)
        total_p = cnn_p + ae_p
        print("  {:<38}  CNN={:.4f} MB + AE={:.4f} MB = {:.4f} MB".format(
            label, size_mb(cnn_p), size_mb(ae_p), size_mb(total_p)))

    print()


if __name__ == "__main__":
    main()
