import torch
from utils import *
   
class HDClassifier:
    def __init__(self, hd_dim, num_classes, class_bits=None, in_bits=None, device="cpu"):
        self.device = device
        self.num_classes = num_classes
        self.classHVs = torch.zeros(num_classes, hd_dim, device=self.device)

    def train(self, X, y):
        X = X.to(self.device)
        y = y.to(self.device)
        self.classHVs.index_add_(0, y, X)
    
    def train_iterative(self, X, y, e, bs, lr=1.0):
        X = X.to(self.device)
        y = y.to(self.device)

        N = X.size(0)
    
        with torch.no_grad():
            y = y.long()
            N = X.size(0)

            for epoch in range(e):
                for start in range(0, N, bs):
                    end = min(start + bs, N)
                    Xb = X[start:end]            
                    yb = y[start:end]      

                    sim = Xb @ self.classHVs.T   
                    pb = sim.argmax(dim=1) 

                    wrong = pb.ne(yb)      
                    if not wrong.any():
                        continue

                    Xw = Xb[wrong]              
                    yw = yb[wrong]        
                    pw = pb[wrong]        

                    add = torch.zeros_like(self.classHVs)
                    sub = torch.zeros_like(self.classHVs)

                    add.index_add_(0, yw, lr * Xw)         
                    sub.index_add_(0, pw, lr * Xw)    

                    self.classHVs.add_(add).sub_(sub)



    def test(self, X, y, quant):
        X = X.to(self.device)
        y = y.to(self.device)

        pred = torch.argmax(X @ self.classHVs.T  , dim=1)      
        acc = (pred == y).float().mean()

        return pred, acc
