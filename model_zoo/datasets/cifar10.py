import os
import torch 

from torch.utils.data.dataset import Subset
from torchvision.datasets import CIFAR10
import torchvision.transforms as tvt
import math
import random

import numpy as np
from torch.utils.data import DataLoader


def random_split(dataset, lengths, generator=None):
    if sum(lengths) != len(dataset):
        raise ValueError("Sum of input lengths does not equal the length of the dataset.")
    if generator is None:
        generator = torch.Generator()
    # Set the seed of the generator
    if isinstance(generator, torch.Generator):
        torch.manual_seed(generator.seed())

    indices = torch.randperm(len(dataset), generator=generator).tolist()

    split_datasets = []
    current_idx = 0

    for length in lengths:
        split_indices = indices[current_idx:current_idx + length]
        split_dataset = torch.utils.data.Subset(dataset, split_indices)
        split_datasets.append(split_dataset)
        current_idx += length

    return split_datasets

def dataset_exists(root, train=True):
    # CIFAR10 structure: cifar-10-batches-py/ exists in train and test
    expected_folder = os.path.join(root, "cifar-10-batches-py")
    return os.path.exists(expected_folder)

def _dirichlet_partition_indices(
    y: np.ndarray,
    num_clients: int,
    alpha: float = 0.1,
    seed: int = 42,
    min_size: int = 1,
    max_tries: int = 10,
) -> list[list[int]]:
    """
    Return a list of index-lists (relative to y) for each client using
    class-wise Dirichlet(alpha) proportions. y is a 1D array of labels
    for the array slice being partitioned (e.g., the train split).
    """
    rng = np.random.default_rng(seed)
    num_classes = int(np.max(y)) + 1
    cls_to_pos = {c: np.where(y == c)[0] for c in range(num_classes)}

    for _ in range(max_tries):
        splits = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            pos = cls_to_pos[c].copy()
            rng.shuffle(pos)
            n_c = len(pos)
            p = rng.dirichlet(alpha * np.ones(num_clients))
            counts = rng.multinomial(n_c, p)
            start = 0
            for cid, cnt in enumerate(counts):
                if cnt > 0:
                    splits[cid].extend(pos[start:start+cnt].tolist())
                start += cnt

        sizes = [len(ix) for ix in splits]
        if min(sizes) >= min_size:
            for s in splits:
                rng.shuffle(s)
            return splits

    # Fallback (rare): almost-even split
    print("[WARN] Dirichlet partition kept producing empties; falling back to IID-ish.")
    N = len(y)
    perm = rng.permutation(N).tolist()
    shard = N // num_clients
    out = [perm[i*shard:(i+1)*shard] for i in range(num_clients-1)]
    out.append(perm[(num_clients-1)*shard:])
    return out

def load_train_val_client_loaders(
    num_clients: int,
    batch_size: int = 64,
    train_val_split: float = 0.9,
    cuda: bool = False,
    alpha: float | None = 0.1,   # None/0 => IID split; >0 => Dirichlet non-IID
    seed: int = 42,
    shuffle_val: bool = False,
):
    """
    Return (client_train_loaders, val_loader).

    - Splits CIFAR-10 train set into train/val once (random, reproducible via seed).
    - Partitions the *train* split across clients:
        * IID-ish even split if alpha<=0 or None
        * Dirichlet(alpha) non-IID if alpha>0
    - Each client loader uses the same train-time transforms (crop/flip/normalize).
    - Validation loader uses eval-time transforms (normalize only).
    """
    loader_kwargs = {'num_workers': 0, 'pin_memory': False} if cuda else {}

    transform_train = tvt.Compose([
        tvt.RandomCrop(32, padding=4),
        tvt.RandomHorizontalFlip(),
        tvt.ToTensor(),
        tvt.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_val = tvt.Compose([
        tvt.ToTensor(),
        tvt.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    root = os.path.join("datasets", "cifar10")
    download = not dataset_exists(root, train=True)
    print(f"Loading CIFAR10 train dataset from {root}, download={download}")

    full = CIFAR10(root=root, train=True, download=download, transform=transform_train)

    # train/val split (by indices on 'full')
    N = len(full)
    rng = torch.Generator().manual_seed(seed)
    train_len = int(train_val_split * N)
    val_len = N - train_len
    train_subset, val_subset = random_split(full, [train_len, val_len], generator=rng)

    # labels aligned with train_subset order
    all_targets = np.array(full.targets)
    train_abs_idx = np.array(train_subset.indices)  # absolute indices into 'full'
    y_train = all_targets[train_abs_idx]           # labels for train subset

    # build per-client relative splits, then map back to absolute indices
    if alpha is not None and alpha > 0:
        rel_splits = _dirichlet_partition_indices(
            y=y_train, num_clients=num_clients, alpha=alpha, seed=seed
        )
        print(f"[Dirichlet non-IID] alpha={alpha}; clients={num_clients}")
    else:
        # IID-ish even split
        rng_np = np.random.default_rng(seed)
        perm = rng_np.permutation(len(train_abs_idx)).tolist()
        shard = len(train_abs_idx) // num_clients
        rel_splits = [perm[i*shard:(i+1)*shard] for i in range(num_clients-1)]
        rel_splits.append(perm[(num_clients-1)*shard:])
        print(f"[IID-ish] clients={num_clients}")

    client_train_loaders = []
    for rel in rel_splits:
        abs_idx = train_abs_idx[rel].tolist()
        ds = Subset(full, abs_idx)     # uses same train transform
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, **loader_kwargs)
        client_train_loaders.append(dl)

    # validation uses eval transform
    val_subset.dataset.transform = transform_val
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=shuffle_val, **loader_kwargs)

    # quick sizes print
    sizes = [len(dl.dataset) for dl in client_train_loaders]
    print("Client train sizes:", sizes)

    return client_train_loaders, val_loader




def load_train_val_data(batch_size=64, train_val_split=0.9, shuffle=True, cuda=False):
    loader_kwargs = {'num_workers': 0, 'pin_memory': False} if cuda else {}
    transform_train = tvt.Compose([ tvt.RandomCrop(32, padding=4), tvt.RandomHorizontalFlip(), tvt.ToTensor(), tvt.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) ])
    loader = torch.utils.data.DataLoader( 
        CIFAR10(os.path.join('datasets', 'cifar10'),
            train=True, download=True, transform=transform_train), 
            batch_size=batch_size, shuffle=shuffle, **loader_kwargs)

    train_len = int(train_val_split * len(loader.dataset))
    val_len = len(loader.dataset) - train_len

    train_data, val_data = random_split(loader.dataset, [train_len, val_len])
    # train_data, val_data = torch.utils.data.random_split(loader.dataset, [train_val_split, 1-train_val_split]) # generator=torch.Generator().manual_seed(42)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)
    return train_loader, val_loader


def load_test_data(batch_size=1000, shuffle=False, sampler=None, cuda=False):
    loader_kwargs = {'num_workers': 0, 'pin_memory': False} if cuda else {}
    transform_test =  tvt.Compose([ tvt.ToTensor(), tvt.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))  ])
    loader = torch.utils.data.DataLoader( 
        CIFAR10(os.path.join('datasets', 'cifar10'), 
        train=False, download=True, transform=transform_test), 
        batch_size=batch_size, shuffle=False, **loader_kwargs)
    return loader