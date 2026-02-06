import torch
from utils import *
  
class HDEncoder:
    def __init__(self, in_dim, hd_dim, type="GP", device="cpu"):
        self.in_dim = in_dim
        self.hd_dim = hd_dim
        self.device = device
        self.type = type

        if self.type == "GP":
            self.proj = GaussianMatrix(in_dim, hd_dim, self.device)
        elif self.type == "RP":
            self.proj = RandomUniform(in_dim, hd_dim, self.device)

    def encode(self, x):
        return x @ self.proj 