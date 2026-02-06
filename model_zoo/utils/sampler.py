# utils/samplers.py
import math, torch
from torch.utils.data import Sampler

class BootstrapSampler(Sampler[int]): 
    """Sample len(dataset) indices WITH replacement (bootstrap)"""
    def __init__(self, dataset_size: int, generator: torch.Generator | None = None):
        self.n = int(dataset_size)
        self.generator = generator

    # implement 
    def __iter__(self):
        # randint is [low, high), so high=self.n
        yield from torch.randint(
            low=0, high=self.n, size=(self.n,),
            generator=self.generator
        ).tolist()

    def __len__(self) -> int:
        return self.n