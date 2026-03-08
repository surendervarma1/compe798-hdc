import torch
from torch.autograd import Variable
import numpy as np
import shutil
import os 
import copy
from time import perf_counter
from torch import nn
# from torch.nn import Module, Sequential
import model_zoo.models as models


__all__ = ['train', 'test', 'train_ae', 'test_mse']


def train(train_loader, model, criterion, optimizer, device):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    

def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        res = []
        for k in topk:
            _, pred = output.topk(k, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            correct_k = correct[:k].flatten().float().sum(0, keepdim=True)
            res.append(correct_k)
        return res


def test(test_loader, model, device, criterion=None):
    top1, top5, test_loss = 0, 0, 0
    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            if(criterion is not None):
                test_loss += criterion(output, target).item()
            prec1, prec5 = accuracy(output.data, target.data, topk=(1, 5))
            top1 += prec1[0]
            top5 += prec5[0]
    top1_acc = 100. * top1 / len(test_loader.sampler)
    top5_acc = 100. * top5 / len(test_loader.sampler)
    if (criterion is not None):
        test_loss /= len(test_loader.sampler)
        return top1_acc, test_loss
    return top1_acc, top5_acc



def train_ae(train_loader, model, criterion, optimizier, device):
    model.train()
    for x, _ in train_loader:
        x = x.to(device)
        optimizier.zero_grad()
        loss = criterion(model(x), x)
        loss.backward()
        optimizier.step()


@torch.no_grad()
def test_mse(test_loader, model, device):
    model.eval()
    loss_fn = nn.MSELoss(reduction="mean")
    total = 0.0
    n = 0
    for x, _ in test_loader:
        x = x.to(device)
        total += float(loss_fn(model(x), x).item())
        n += 1
    return total / max(1, n)