import os
import sys
import math
import time
import argparse as ap

import torch
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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
parser.add_argument('--latent-dim', type=int, default=256)
parser.add_argument('--train-ratio', type=float, default=0.9)
parser.add_argument('--buffer-size', type=int, default=500)
parser.add_argument('--replay-batch-size', type=int, default=64)
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--test-batch-size', type=int, default=500)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--bundle-k', type=int, default=2)
parser.add_argument('--warmup-epochs', type=int, default=5)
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

K = args.bundle_k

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


def kronecker_hadamard(dim, row_index, dev):
    row = torch.ones(1, device=dev)
    num_bits = dim.bit_length() - 1
    for bit in range(num_bits):
        if (row_index >> bit) & 1:
            row = torch.cat([row, -row])
        else:
            row = torch.cat([row, row])
    return row


def build_hadamard_keys(dim, num_keys, dev):
    keys = torch.empty(num_keys, dim, device=dev)
    for i in range(num_keys):
        keys[i] = kronecker_hadamard(dim, i, dev)
    return keys


def hdc_bind_and_bundle(latents, keys, norms):
    bundle = (latents * keys).sum(dim=0) / float(latents.size(0))
    return bundle, norms


def hdc_unbind(bundle, key, norm, K):
    raw = bundle * key
    scaled = raw * float(K)
    recovered = scaled * float(norm)
    return recovered


def verify_hdc(dim, num_keys, dev, trials=50):
    keys = build_hadamard_keys(dim, num_keys, dev)
    cosines = []
    for _ in range(trials):
        vecs = torch.randn(num_keys, dim, device=dev)
        norms = vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        vecs_normed = vecs / norms
        bundle = (vecs_normed * keys).sum(dim=0) / float(num_keys)
        for i in range(num_keys):
            recovered = bundle * keys[i] * float(num_keys) * norms[i].squeeze()
            cos = nn.functional.cosine_similarity(
                vecs[i].unsqueeze(0), recovered.unsqueeze(0)
            ).item()
            cosines.append(cos)
    avg = sum(cosines) / len(cosines)
    expected = 1.0 / math.sqrt(num_keys)
    print("HDC quality check:  K={}, dim={}, avg_cosine={:.4f}, expected~{:.4f}".format(
        num_keys, dim, avg, expected
    ))


class HDCReplayBuffer:
    def __init__(self, latent_dim, K, hdc_keys, store_dtype=torch.float32):
        self.latent_dim = latent_dim
        self.K = K
        self.hdc_keys = hdc_keys
        self.store_dtype = store_dtype
        self.bundles = None
        self.norms = None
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

        all_z = torch.cat(collected, dim=0)

        n_groups = all_z.size(0) // self.K
        if n_groups == 0:
            return 0

        keys_on_dev = self.hdc_keys.to(dev)

        new_bundles = torch.empty(
            n_groups, self.latent_dim,
            dtype=self.store_dtype, device='cpu')
        new_norms = torch.empty(
            n_groups, self.K,
            dtype=self.store_dtype, device='cpu')

        for g in range(n_groups):
            group = all_z[g * self.K: (g + 1) * self.K]
            group_norms = group.norm(dim=1, keepdim=True).clamp(min=1e-8)
            group_normed = group / group_norms
            bundle, _ = hdc_bind_and_bundle(group_normed, keys_on_dev, group_norms)
            new_bundles[g] = bundle.cpu().to(self.store_dtype)
            new_norms[g] = group_norms.squeeze(1).cpu().to(self.store_dtype)

        new_labels = torch.full((n_groups,), label, dtype=torch.long)

        if self.bundles is not None:
            self.bundles = torch.cat([self.bundles, new_bundles], dim=0)
            self.norms = torch.cat([self.norms, new_norms], dim=0)
            self.labels = torch.cat([self.labels, new_labels], dim=0)
        else:
            self.bundles = new_bundles
            self.norms = new_norms
            self.labels = new_labels

        return taken

    @torch.no_grad()
    def sample_balanced_decoded(self, ae_model, total_bs, dev):
        if len(self) == 0:
            return None, None

        classes = self.unique_classes()
        per_class = max(1, total_bs // len(classes))
        keys_on_dev = self.hdc_keys.to(dev)

        all_decoded = []
        all_y = []

        for cls in classes:
            cls_idx = (self.labels == cls).nonzero(as_tuple=True)[0]
            n = min(per_class, len(cls_idx))
            pick = cls_idx[torch.randint(0, len(cls_idx), (n,))]

            bundles_picked = self.bundles[pick].to(dev).to(torch.float32)
            norms_picked = self.norms[pick].to(dev).to(torch.float32)

            random_k = torch.randint(0, self.K, (n,), device=dev)

            z_recovered = torch.empty(n, self.latent_dim, device=dev)
            for j in range(n):
                k_idx = random_k[j].item()
                z_recovered[j] = hdc_unbind(
                    bundles_picked[j],
                    keys_on_dev[k_idx],
                    norms_picked[j, k_idx],
                    self.K)

            decoded = ae_model.decode(z_recovered).clamp(0.0, 1.0)
            all_decoded.append(decoded)
            all_y.append(torch.full((n,), cls, dtype=torch.long, device=dev))

        images = torch.cat(all_decoded, dim=0)
        labels = torch.cat(all_y, dim=0)
        return images, labels


def decoder_warmup(ae_model, train_loaders, hdc_keys, K, latent_dim,
                   warmup_epochs, dev, n_samples=2000):
    print("\n=== DECODER WARM-UP ===")
    print("Collecting {} samples across {} classes...".format(
        n_samples, len(train_loaders)))

    ae_model.eval()
    all_z = []
    all_imgs = []
    per_class = n_samples // len(train_loaders)

    with torch.no_grad():
        for loader in train_loaders:
            collected = 0
            for x, _ in loader:
                if collected >= per_class:
                    break
                x = x.to(dev)
                z = ae_model.encode(x)
                keep = min(per_class - collected, z.size(0))
                all_z.append(z[:keep])
                all_imgs.append(x[:keep])
                collected += keep

    clean_z = torch.cat(all_z, dim=0)
    clean_imgs = torch.cat(all_imgs, dim=0)
    print("Collected {} latent vectors.".format(clean_z.size(0)))

    n_groups = clean_z.size(0) // K
    keys_on_dev = hdc_keys.to(dev)

    noisy_z_list = []
    target_img_list = []

    for g in range(n_groups):
        group_z = clean_z[g * K: (g + 1) * K]
        group_imgs = clean_imgs[g * K: (g + 1) * K]

        group_norms = group_z.norm(dim=1, keepdim=True).clamp(min=1e-8)
        group_normed = group_z / group_norms

        bundle = (group_normed * keys_on_dev).sum(dim=0) / float(K)

        for i in range(K):
            raw = bundle * keys_on_dev[i]
            recovered = raw * float(K) * group_norms[i].squeeze()
            noisy_z_list.append(recovered)
            target_img_list.append(group_imgs[i])

    noisy_z_all = torch.stack(noisy_z_list, dim=0)
    target_imgs_all = torch.stack(target_img_list, dim=0)

    for p in ae_model.dec.parameters():
        p.requires_grad = True
    for p in ae_model.dec_fc.parameters():
        p.requires_grad = True

    optimizer_dec = torch.optim.Adam(
        list(ae_model.dec.parameters()) + list(ae_model.dec_fc.parameters()),
        lr=5e-4, weight_decay=1e-5)
    mse_loss = nn.MSELoss()

    batch_sz = 64
    n_train = noisy_z_all.size(0)

    for epoch in range(warmup_epochs):
        ae_model.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_sz):
            idx = perm[start: start + batch_sz]
            z_batch = noisy_z_all[idx]
            img_batch = target_imgs_all[idx]

            optimizer_dec.zero_grad()
            decoded = ae_model.decode(z_batch).clamp(0.0, 1.0)
            loss = mse_loss(decoded, img_batch)
            loss.backward()
            optimizer_dec.step()

            running_loss += loss.item()
            n_batches += 1

        avg = running_loss / max(1, n_batches)
        print("  warm-up epoch {}/{} decoder MSE = {:.6f}".format(
            epoch + 1, warmup_epochs, avg))

    ae_model.eval()
    for p in ae_model.parameters():
        p.requires_grad = False

    print("=== Decoder warm-up complete ===\n")


if not (latent_dim > 0 and (latent_dim & (latent_dim - 1)) == 0):
    raise ValueError("latent-dim must be a power of 2, got {}".format(latent_dim))

hdc_keys = build_hadamard_keys(latent_dim, K, device)
verify_hdc(latent_dim, K, device)
buffer = HDCReplayBuffer(latent_dim, K, hdc_keys)

bundles_per_class = args.buffer_size // K
print("\nConfig: buffer_size={}/class, bundle_k={}, latent_dim={}".format(
    args.buffer_size, K, latent_dim))
print("Compression: {}:1 ({} latents -> {} bundles per class)".format(
    K, args.buffer_size, bundles_per_class))
print("Replay batch size: {}".format(args.replay_batch_size))

decoder_warmup(
    ae_model=ae,
    train_loaders=train_class_loaders,
    hdc_keys=hdc_keys,
    K=K,
    latent_dim=latent_dim,
    warmup_epochs=args.warmup_epochs,
    dev=device,
    n_samples=5000 if args.dataset in ('cifar10', 'cifar100') else 3000,
)

print("\n=== CLASS-SEQUENTIAL TRAINING BEGINS ===\n")
start = time.time()

for c in range(out_classes):
    print(" --- Training on Class {} ---".format(c))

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
    if num_seen > 0:
        print("    replay: {} samples/batch ({} per class x {} classes, capped {})".format(
            effective_replay_bs, args.replay_batch_size, num_seen, args.replay_cap))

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
        print("   Class {} Accuracy = {:.2f}".format(k, accuracy))
    accuracy, _ = test(all_valid_loader, eval_model, device, criterion)
    print("   Overall Accuracy = {:.2f}\n".format(accuracy))

    new_data = dataset.get_dataset_subset(c, args.buffer_size, seed=seed)
    store_loader = dataset.get_loader(
        new_data, batch_size=args.buffer_size, shuffle=True, cuda=False)
    buffer.add_class(ae, store_loader, c, args.buffer_size, device)
    print("   Buffer: {} bundles (~{} recoverable samples)\n".format(
        len(buffer), len(buffer) * K))


train_accuracy, _ = test(all_train_loader, eval_model, device, criterion)
valid_accuracy, _ = test(all_valid_loader, eval_model, device, criterion)
test_accuracy, _ = test(all_test_loader, eval_model, device, criterion)

torch.save({
    "training_epochs": args.epochs,
    "weights": cnn.state_dict(),
    "train_accuracy": train_accuracy,
    "valid_accuracy": valid_accuracy,
    "test_accuracy": test_accuracy,
    "bundle_k": K,
    "latent_dim": latent_dim,
    "buffer_size": args.buffer_size,
    "warmup_epochs": args.warmup_epochs,
    "lr": args.lr,
}, args.checkpoint)

elapsed = (time.time() - start) / 60
print("\nElapsed time = {:.2f} minutes".format(elapsed))
print("TRAIN ACCURACY = {}".format(train_accuracy))
print("VALID ACCURACY = {}".format(valid_accuracy))
print("TEST  ACCURACY = {}".format(test_accuracy))
