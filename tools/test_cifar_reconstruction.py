import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

import torch
import torch.nn.functional as F
import numpy as np

from model_zoo import models, datasets


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='cifar10')
parser.add_argument('--ae-weights', type=str, required=True)
parser.add_argument('--latent-dim', type=int, default=None)
parser.add_argument('--bundle-k', type=int, default=2)
parser.add_argument('--n-images', type=int, default=8)
parser.add_argument('--output', type=str, default='cifar10_hdc_reconstruction.png')
args = parser.parse_args()


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

if args.dataset == 'mnist':
    in_ch = 1
elif args.dataset == 'cifar10':
    in_ch = 3
elif args.dataset == 'cifar100':
    in_ch = 3

ae_data = torch.load(args.ae_weights, map_location=device)
ae_state = ae_data['weights'] if isinstance(ae_data, dict) and 'weights' in ae_data else ae_data
if args.latent_dim is None:
    detected = ae_state['enc_fc.weight'].shape[0]
    print("Auto-detected latent_dim={}".format(detected))
    args.latent_dim = detected

ae = models.ConvAE(in_ch=in_ch, latent_dim=args.latent_dim)
ae.to(device)
ae.load_state_dict(ae_state)
ae.eval()

dataset_mod = datasets.__dict__[args.dataset]
test_loader = dataset_mod.load_test_data(
    batch_size=args.n_images * args.bundle_k, cuda=torch.cuda.is_available())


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


K = args.bundle_k
keys = build_hadamard_keys(args.latent_dim, K, device)

images_batch, labels_batch = next(iter(test_loader))
images_batch = images_batch.to(device)

with torch.no_grad():
    latents = ae.encode(images_batch)
    clean_recon = ae.decode(latents).clamp(0.0, 1.0)

    n_groups = latents.size(0) // K
    noisy_recon_list = []

    for g in range(n_groups):
        group_z = latents[g * K: (g + 1) * K]
        group_norms = group_z.norm(dim=1, keepdim=True).clamp(min=1e-8)
        group_normed = group_z / group_norms

        bundle = (group_normed * keys).sum(dim=0) / float(K)

        for i in range(K):
            raw = bundle * keys[i]
            recovered = raw * float(K) * group_norms[i].squeeze()
            decoded = ae.decode(recovered.unsqueeze(0)).clamp(0.0, 1.0)
            noisy_recon_list.append(decoded)

    noisy_recon = torch.cat(noisy_recon_list, dim=0)

n_show = min(args.n_images, n_groups * K)

originals = images_batch[:n_show].cpu().numpy()
clean = clean_recon[:n_show].cpu().numpy()
noisy = noisy_recon[:n_show].cpu().numpy()

mse_clean_vals = []
mse_noisy_vals = []
for i in range(n_show):
    orig_flat = images_batch[i].view(-1)
    clean_flat = clean_recon[i].view(-1)
    noisy_flat = noisy_recon[i].view(-1)

    mse_c = F.mse_loss(clean_flat, orig_flat).item()
    mse_n = F.mse_loss(noisy_flat, orig_flat).item()

    mse_clean_vals.append(mse_c)
    mse_noisy_vals.append(mse_n)

print("=== Reconstruction quality ({}, K={}) ===".format(args.dataset.upper(), K))
print("Avg MSE (clean AE recon):    {:.6f}".format(np.mean(mse_clean_vals)))
print("Avg MSE (HDC noisy recon):   {:.6f}".format(np.mean(mse_noisy_vals)))
print("MSE increase from HDC noise: {:.2f}x".format(
    np.mean(mse_noisy_vals) / max(np.mean(mse_clean_vals), 1e-10)))

with torch.no_grad():
    lat_clean = latents[:n_show]
    lat_noisy_list = []
    for g in range(n_groups):
        group_z = latents[g * K: (g + 1) * K]
        group_norms = group_z.norm(dim=1, keepdim=True).clamp(min=1e-8)
        group_normed = group_z / group_norms
        bundle = (group_normed * keys).sum(dim=0) / float(K)
        for i in range(K):
            raw = bundle * keys[i]
            recovered = raw * float(K) * group_norms[i].squeeze()
            lat_noisy_list.append(recovered)
    lat_noisy = torch.stack(lat_noisy_list[:n_show], dim=0)

    cos_sims = F.cosine_similarity(lat_clean, lat_noisy, dim=1)
    print("Avg cosine sim (latent space): {:.4f}  (theory: {:.4f})".format(
        cos_sims.mean().item(), 1.0 / (K ** 0.5)))

try:
    from PIL import Image, ImageDraw, ImageFont

    def tensor_to_pil(t):
        if t.shape[0] == 1:
            arr = (t[0] * 255).clip(0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode='L').convert('RGB')
        else:
            arr = (t.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode='RGB')

    cell_size = 96
    pad = 4
    cols = n_show
    rows = 3
    label_height = 24

    width = cols * (cell_size + pad) + pad
    height = rows * (cell_size + pad) + pad + rows * label_height
    canvas = Image.new('RGB', (width, height), (255, 255, 255))

    row_labels = ["Original", "AE Recon (clean)", "AE + HDC K={} (noisy)".format(K)]
    data_rows = [originals, clean, noisy]

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    for r in range(rows):
        y_label = pad + r * (cell_size + pad + label_height)
        y_img = y_label + label_height

        draw.text((pad + 2, y_label + 2), row_labels[r], fill=(0, 0, 0), font=font)

        for c in range(cols):
            x = pad + c * (cell_size + pad)
            img = tensor_to_pil(data_rows[r][c])
            img = img.resize((cell_size, cell_size), Image.NEAREST)
            canvas.paste(img, (x, y_img))

    canvas.save(args.output)
    print("Saved: {}".format(args.output))

except ImportError:
    print("PIL not available, skipping image save")
