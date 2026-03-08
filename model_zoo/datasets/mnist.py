import os
import torch
 
from torch.utils.data.dataset import Subset
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import MNIST
import torchvision.transforms as tvt
import math
import random


def apply_transform(train):
    if train:
        return tvt.Compose([tvt.CenterCrop(32), tvt.RandomHorizontalFlip(), tvt.ToTensor()])
    else:
        return tvt.Compose([tvt.CenterCrop(32), tvt.ToTensor()])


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
        split_dataset = Subset(dataset, split_indices)
        split_datasets.append(split_dataset)
        current_idx += length
    return split_datasets


def get_dataset(train=True, root=os.path.join("datasets", "mnist")):
    return MNIST(root, train=train, download=True, transform=apply_transform(train), target_transform=lambda y: torch.tensor(y, dtype=torch.int64)  )


def get_dataset_subset(C, N, train=True, root=os.path.join("datasets", "mnist"), seed=None):
    ds = get_dataset(train=train, root=root)
    targets = ds.targets
    if not torch.is_tensor(targets):
        targets = torch.tensor(targets)
    idx = (targets == C).nonzero(as_tuple=True)[0]

    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(idx), generator=g)
        idx = idx[perm]
    idx = idx[: min(N, len(idx))].tolist()
    return Subset(ds, idx)


def combine_datasets(a, b):
    return ConcatDataset([a, b])


def get_loader(ds, batch_size=64, shuffle=True, cuda=False):
    loader_kwargs = {"num_workers": 0, "pin_memory": False} if cuda else {}
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)


def load_train_val_data(batch_size=64, train_val_split=0.9, shuffle=True, cuda=False):
    loader_kwargs = {"num_workers": 0, "pin_memory": False} if cuda else {}
    dataset = get_dataset(train=True, root=os.path.join("datasets", "mnist"))
    loader = get_loader(dataset, batch_size=batch_size, shuffle=shuffle)   
    train_len = int(train_val_split * len(loader.dataset))
    val_len = len(loader.dataset) - train_len
    train_data, val_data = random_split(dataset, [train_len, val_len])
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)
    return train_loader, val_loader


def load_test_data(batch_size=1000, shuffle=False, sampler=None, cuda=False):
    return get_loader( get_dataset(train=False, root=os.path.join("datasets", "mnist")), batch_size=batch_size, shuffle=False)
            

def load_per_class(batch_size=64, train=True, shuffle=True, cuda=False, root=os.path.join("datasets", "mnist")):
    loader_kwargs = {"num_workers": 0, "pin_memory": False} if cuda else {}
    ds = get_dataset(train=train, root=os.path.join("datasets", "mnist"))
    targets = ds.targets
    if not torch.is_tensor(targets):
        targets = torch.tensor(targets)
    loaders = []
    datasets = []
    for c in range(10):
        idx = (targets == c).nonzero(as_tuple=True)[0].tolist()
        subset = Subset(ds, idx)
        datasets.append(subset)
        loaders.append( DataLoader(subset, batch_size=batch_size, shuffle=shuffle, **loader_kwargs) )
    return datasets, loaders