import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse as ap
import time

import torch
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as T

from model_zoo.utils import *
from model_zoo import datasets
from model_zoo import models


parser = ap.ArgumentParser()
parser.add_argument('--cnn', type=str, required=True)
parser.add_argument('--ae', type=str, required=True)
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--ae-weights', type=str, required=True)
parser.add_argument('--cnn-weights', type=str, required=False)
parser.add_argument('--latent-dim', type=int, default=1024)
parser.add_argument('--train-ratio', type=float, default=0.9)
parser.add_argument('--buffer-size', type=int, default=500)
parser.add_argument('--replay-batch-size', type=int, default=500)
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--test-batch-size', type=int, default=500)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--replay-cap', type=int, default=512)
args = parser.parse_args()


seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if cuda else 'cpu')
print("Device: {}".format(device))

if cuda:
    torch.backends.cudnn.deterministic = False
    map_location = None
else:
    map_location = lambda storage, loc: storage

dataset = datasets.__dict__[args.dataset]
all_test_loader = dataset.load_test_data(batch_size=args.test_batch_size, cuda=cuda)
all_train_loader, all_valid_loader = dataset.load_train_val_data(
    batch_size=args.batch_size, train_val_split=args.train_ratio, cuda=cuda)

train_class_datasets, train_class_loaders = dataset.load_per_class(
    batch_size=64, train=True, shuffle=True, cuda=cuda)
test_class_datasets, test_class_loaders = dataset.load_per_class(
    batch_size=1000, train=False, shuffle=False, cuda=cuda)

if args.dataset == 'mnist':
    input_channels = 1
    out_classes = 10
elif args.dataset == 'cifar10':
    input_channels = 3
    out_classes = 10
elif args.dataset == 'cifar100':
    input_channels = 3
    out_classes = 100


if args.dataset in ('cifar10', 'cifar100'):
    _norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    _norm_std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    def normalize_for_cnn(x):
        return (x - _norm_mean) / _norm_std
else:
    def normalize_for_cnn(x):
        return x


augment_cifar = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(p=0.5),
])


class NormCNN(nn.Module):
    def __init__(self, model, nfn):
        super().__init__()
        self.model = model
        self._nfn = nfn

    def forward(self, x):
        return self.model(self._nfn(x))


cnn = models.__dict__[args.cnn](input_channels=input_channels, out_classes=out_classes)
cnn.to(device)
if args.cnn_weights is None:
    for name, module in cnn.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0)
else:
    cnn_data = torch.load(args.cnn_weights, map_location=map_location)
    cnn.load_state_dict(cnn_data['weights'])

criterion = torch.nn.CrossEntropyLoss()
criterion.to(device)

eval_model = NormCNN(cnn, normalize_for_cnn)

ae_data = torch.load(args.ae_weights, map_location=map_location)
ae_state = ae_data['weights'] if isinstance(ae_data, dict) and 'weights' in ae_data else ae_data
detected_latent_dim = ae_state['enc_fc.weight'].shape[0]

if args.latent_dim != detected_latent_dim:
    print("WARNING: --latent-dim {} does not match AE checkpoint (detected {}). "
          "Using checkpoint value.".format(args.latent_dim, detected_latent_dim))

latent_dim = detected_latent_dim

ae = models.__dict__[args.ae](in_ch=input_channels, latent_dim=latent_dim)
ae.to(device)
ae.load_state_dict(ae_state)
ae.eval()
for p in ae.parameters():
    p.requires_grad = False


class LatentReplayBuffer:
    def __init__(self, latent_dim, store_dtype=torch.float16):
        self.latent_dim = latent_dim
        self.store_dtype = store_dtype
        self.data = None
        self.labels = None

    def __len__(self):
        return 0 if self.labels is None else int(self.labels.numel())

    def unique_classes(self):
        if self.labels is None:
            return []
        return sorted(self.labels.unique().tolist())

    @torch.no_grad()
    def add_class(self, ae_model, loader, label, n_samples, dev):
        ae_model.eval()
        collected = []
        taken = 0
        for x, _ in loader:
            if taken >= n_samples:
                break
            x = x.to(dev, non_blocking=True)
            z = ae_model.encode(x)
            keep = min(n_samples - taken, z.size(0))
            collected.append(z[:keep])
            taken += keep

        if not collected:
            return 0

        new_z = torch.cat(collected, dim=0).detach().cpu().to(self.store_dtype)
        new_y = torch.full((new_z.size(0),), label, dtype=torch.long)

        if self.data is not None:
            self.data = torch.cat([self.data, new_z], dim=0)
            self.labels = torch.cat([self.labels, new_y], dim=0)
        else:
            self.data = new_z
            self.labels = new_y

        return taken

    @torch.no_grad()
    def sample_balanced_decoded(self, ae_model, total_bs, dev):
        if len(self) == 0:
            return None, None

        classes = self.unique_classes()
        per_class = max(1, total_bs // len(classes))

        all_z = []
        all_y = []
        for cls in classes:
            cls_idx = (self.labels == cls).nonzero(as_tuple=True)[0]
            n = min(per_class, len(cls_idx))
            pick = cls_idx[torch.randint(0, len(cls_idx), (n,))]
            all_z.append(self.data[pick].to(dev).to(torch.float32))
            all_y.append(torch.full((n,), cls, dtype=torch.long, device=dev))

        z = torch.cat(all_z, dim=0)
        y = torch.cat(all_y, dim=0)
        decoded = ae_model.decode(z).clamp(0.0, 1.0)
        return decoded, y


buffer = LatentReplayBuffer(latent_dim)

print("Training begins\n")
start = time.time()

for c in range(out_classes):
    print(" - Training on Class {}\n".format(c))

    if args.dataset in ('cifar10', 'cifar100'):
        optimizer = torch.optim.SGD(
            cnn.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-5)
    else:
        optimizer = torch.optim.Adam(
            cnn.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = None

    cnn.train()
    class_loader = train_class_loaders[c]

    num_seen = len(buffer.unique_classes())
    effective_replay_bs = min(args.replay_batch_size * max(1, num_seen), args.replay_cap)

    for epoch in range(args.epochs):
        running_loss = 0.0
        num_batches = 0

        for x_batch, y_batch in class_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            if args.dataset in ('cifar10', 'cifar100'):
                with torch.no_grad():
                    z_new = ae.encode(x_batch)
                    combined_x = ae.decode(z_new).clamp(0.0, 1.0)
            else:
                combined_x = x_batch

            combined_y = y_batch

            xr, yr = buffer.sample_balanced_decoded(ae, effective_replay_bs, device)
            if xr is not None:
                combined_x = torch.cat([combined_x, xr], dim=0)
                combined_y = torch.cat([combined_y, yr], dim=0)

            if args.dataset in ('cifar10', 'cifar100'):
                combined_x = augment_cifar(combined_x)

            x_input = normalize_for_cnn(combined_x)

            optimizer.zero_grad(set_to_none=True)
            logits = cnn(x_input)
            loss = criterion(logits, combined_y)

            loss.backward()
            nn.utils.clip_grad_norm_(cnn.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        if scheduler is not None:
            scheduler.step()

        avg_loss = running_loss / max(1, num_batches)
        print("    epoch {}/{} loss={:.4f}".format(epoch + 1, args.epochs, avg_loss))

    cnn.eval()
    for k in range(out_classes):
        accuracy, _ = test(test_class_loaders[k], eval_model, device, criterion)
        print("   - Class {} Accuracy = {:.2f}".format(k, accuracy))
    accuracy, _ = test(all_valid_loader, eval_model, device, criterion)
    print("   - Overall Accuracy = {:.2f}\n\n".format(accuracy))

    new_data = dataset.get_dataset_subset(c, args.buffer_size, seed=seed)
    store_loader = dataset.get_loader(
        new_data, batch_size=args.buffer_size, shuffle=True, cuda=False)
    buffer.add_class(ae, store_loader, c, args.buffer_size, device)
    print("   Buffer: {} latent vectors\n".format(len(buffer)))


train_accuracy, _ = test(all_train_loader, eval_model, device, criterion)
valid_accuracy, _ = test(all_valid_loader, eval_model, device, criterion)
test_accuracy, _ = test(all_test_loader, eval_model, device, criterion)

torch.save({
    "training_epochs": args.epochs,
    "weights": cnn.state_dict(),
    "train_accuracy": train_accuracy,
    "valid_accuracy": valid_accuracy,
    "test_accuracy": test_accuracy,
}, args.checkpoint)

print("Elapsed time in minutes = {}".format((time.time() - start) / 60))
print("TRAIN ACCURACY = {}".format(train_accuracy))
print("VALID ACCURACY = {}".format(valid_accuracy))
print("TEST  ACCURACY = {}".format(test_accuracy))
