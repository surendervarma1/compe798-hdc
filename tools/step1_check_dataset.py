import torch
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torchvision.transforms as T

MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2470, 0.2435, 0.2616)

def main():
    print("="*55)
    print("STEP 1: Dataset sanity check (CIFAR-10)")
    print("="*55)

    tfm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    train = CIFAR10(root="datasets/cifar10", train=True, download=True, transform=tfm)
    test  = CIFAR10(root="datasets/cifar10", train=False, download=True, transform=tfm)

    train_loader = DataLoader(train, batch_size=4, shuffle=True, num_workers=0)
    x, y = next(iter(train_loader))

    print("Train size:", len(train), " Test size:", len(test))
    print("Batch x:", tuple(x.shape), "Batch y:", y.tolist())
    print("x stats: mean=", float(x.mean()), "std=", float(x.std()))
    print("OK")

if __name__ == "__main__":
    main()
