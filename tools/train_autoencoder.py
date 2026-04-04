import os 
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import argparse as ap
import torch
from torch import nn
from model_zoo.utils import *
from model_zoo import datasets
from model_zoo import models
import time
import copy

parser = ap.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--checkpoint', type=str, required=True, help='prefix name for the checkpoints')
parser.add_argument('--weights', type=str, required=False)
parser.add_argument('--train-ratio', type=float, default=0.9)
parser.add_argument('--batch-size', type=int, default=64, help='input batch size for training (default: 64)')
parser.add_argument('--test-batch-size', type=int, default=500, help='input batch size for testing (default: 100)')
parser.add_argument('--epochs', type=int, default=50, help='number of epochs to train (default: 50)')
args = parser.parse_args()


cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if cuda else 'cpu')
print("Device: {}".format(device))

if cuda:
    torch.backends.cudnn.deterministic=False
    map_location = None
else:
    map_location = lambda storage, loc: storage

dataset = datasets.__dict__[args.dataset]
test_loader = dataset.load_test_data(batch_size=args.test_batch_size, cuda=cuda)
train_loader, valid_loader = dataset.load_train_val_data(batch_size=args.batch_size, train_val_split=args.train_ratio, cuda=cuda)

if args.dataset == 'mnist':
    input_channels = 1
elif args.dataset == 'cifar10' or args.dataset == 'cifar100':
    input_channels = 3

model = models.__dict__[args.model](in_ch=input_channels, latent_dim=1024) 
model.to(device)

if args.weights is None:
    for name, module in model.named_modules():
       if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
           torch.nn.init.xavier_uniform_(module.weight)
           module.bias.data.fill_(0)
else:
    input_data = torch.load(args.weights, map_location=map_location)
    model.load_state_dict(input_data['weights'])

criterion = torch.nn.MSELoss()
criterion.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)


print("Training begins\n")



start = time.time()
best_mse = float('inf')
best_model = None
for epoch in range(1, args.epochs+1):
    train_ae(train_loader, model, criterion, optimizer, device)
    scheduler.step()
    mse = test_mse(valid_loader, model, device)
    print("Epoch {}: MSE = {:.6f}".format(epoch, mse))
    if mse < best_mse:
        best_mse = mse
        best_model = copy.deepcopy(model)
        print("  -> New best model saved (MSE improved)")

train_mse = test_mse(train_loader, best_model, device)
valid_mse = test_mse(valid_loader, best_model, device)
test_mse_val = test_mse(test_loader, best_model, device)

torch.save({"training_epochs": args.epochs, "weights": best_model.state_dict(),
            "train_mse": train_mse, "valid_mse": valid_mse, "test_mse": test_mse_val},
            args.checkpoint)

print("Elapsed time in minutes = {}".format((time.time()-start)/60))
print("TRAIN MSE = {}".format(train_mse))
print("VALID MSE = {}".format(valid_mse))
print("TEST  MSE = {}".format(test_mse_val))
print("\n\n\n\n\n\n\n\n\n")
