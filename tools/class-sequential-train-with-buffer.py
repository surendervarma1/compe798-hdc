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
parser.add_argument('--buffer-size', type=int, default=100, help='memory buffer size (default: 64)')
parser.add_argument('--batch-size', type=int, default=64, help='input batch size for training (default: 64)')
parser.add_argument('--test-batch-size', type=int, default=500, help='input batch size for testing (default: 100)')
parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 200)')
args = parser.parse_args()

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if cuda else 'cpu')
print("Device: {}".format(device))

if cuda:
    torch.backends.cudnn.deterministic=False
    map_location = None
else:
    map_location = lambda storage, loc: storage

dataset = datasets.__dict__[args.dataset]
all_test_loader = dataset.load_test_data(batch_size=args.test_batch_size, cuda=cuda)
all_train_loader, all_valid_loader = dataset.load_train_val_data(batch_size=args.batch_size, train_val_split=args.train_ratio, cuda=cuda)


train_class_datasets, train_class_loaders = dataset.load_per_class(batch_size=64, train=True, shuffle=True, cuda=cuda)
test_class_datasets, test_class_loaders  = dataset.load_per_class(batch_size=1000, train=False, shuffle=False, cuda=cuda)

if args.dataset == 'mnist':
    input_channels = 1
    out_classes = 10
elif args.dataset == 'cifar10':
    input_channels = 3
    out_classes = 10
elif args.dataset == 'cifar100':
    input_channels = 3
    out_classes = 100


model = models.__dict__[args.model](input_channels=input_channels, out_classes=out_classes)
model.to(device)

if args.weights is None:
    for name, module in model.named_modules():
       if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
           torch.nn.init.xavier_uniform_(module.weight)
           module.bias.data.fill_(0)
else:
    input_data = torch.load(args.weights, map_location=map_location)
    model.load_state_dict(input_data['weights'])

criterion = torch.nn.CrossEntropyLoss()
criterion.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[150, 250, 350], gamma=.1)

buffer_data = None

print("Training begins\n")
start = time.time()
for c in range(out_classes):
    print(" - Training on Class {}\n".format(c))
    train_data = train_class_datasets[c]
    if buffer_data is not None:
        train_data = dataset.combine_datasets(train_data, buffer_data)
        train_loader = dataset.get_loader(train_data, batch_size=64, shuffle=True, cuda=False)
    else:
        train_loader = train_class_loaders[c]
    test_loader = test_class_loaders[c]
    # train
    for epoch in range(args.epochs):
        train(train_loader, model, criterion, optimizer, device)
        scheduler.step()
    # test
    for k in range(out_classes):
        test_loader = test_class_loaders[k]
        accuracy, _ = test(test_loader, model, device, criterion)
        print("   - Class {} Accuracy = {:.2f}".format(k, accuracy))
    accuracy, _ = test(all_valid_loader, model, device, criterion)
    print("   - Overall Accuracy = {:.2f}\n\n".format(accuracy))
    # build buffer
    new_data = dataset.get_dataset_subset(c, args.buffer_size, seed=seed)
    if buffer_data is not None:
        buffer_data = dataset.combine_datasets(buffer_data, new_data)
    else:
        buffer_data = new_data


            
train_accuracy, _ = test(all_train_loader, model, device, criterion)
valid_accuracy, _ = test(all_valid_loader, model, device, criterion)
test_accuracy, _ = test(all_test_loader, model, device, criterion)

torch.save({"training_epochs": args.epochs, "weights": model.state_dict(), 
            "train_accuracy": train_accuracy, "valid_accuracy": valid_accuracy, "test_accuracy": test_accuracy}, 
            args.checkpoint)

print("Elapsed time in minutes = {}".format((time.time()-start)/60))
print("TRAIN ACCURACY = {}".format(train_accuracy))
print("VALID ACCURACY = {}".format(valid_accuracy))
print("TEST  ACCURACY = {}".format(test_accuracy))
print("\n\n\n\n\n\n\n\n\n")
