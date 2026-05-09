import torch
from torch import nn


class TinyAE(nn.Module):
    def __init__(self, in_ch=1, latent_dim=16, img_size=32):
        super().__init__()
        self.in_ch = in_ch
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.enc_fc = nn.Linear(in_ch * img_size * img_size, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, in_ch * img_size * img_size)
        self.dec = nn.Identity()

    def encode(self, x):
        return self.enc_fc(x.view(x.size(0), -1))

    def decode(self, z):
        out = self.dec_fc(z)
        return out.view(z.size(0), self.in_ch, self.img_size, self.img_size)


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
            x = x.to(dev)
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
        all_z, all_y = [], []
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
    return bundle * key * float(K) * float(norm)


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
            x = x.to(dev)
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
        new_bundles = torch.empty(n_groups, self.latent_dim,
                                  dtype=self.store_dtype, device='cpu')
        new_norms = torch.empty(n_groups, self.K,
                                dtype=self.store_dtype, device='cpu')
        for g in range(n_groups):
            group = all_z[g * self.K: (g + 1) * self.K]
            gn = group.norm(dim=1, keepdim=True).clamp(min=1e-8)
            normed = group / gn
            bundle, _ = hdc_bind_and_bundle(normed, keys_on_dev, gn)
            new_bundles[g] = bundle.cpu().to(self.store_dtype)
            new_norms[g] = gn.squeeze(1).cpu().to(self.store_dtype)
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
        all_decoded, all_y = [], []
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
                    bundles_picked[j], keys_on_dev[k_idx],
                    norms_picked[j, k_idx], self.K)
            decoded = ae_model.decode(z_recovered).clamp(0.0, 1.0)
            all_decoded.append(decoded)
            all_y.append(torch.full((n,), cls, dtype=torch.long, device=dev))
        return torch.cat(all_decoded, dim=0), torch.cat(all_y, dim=0)


class NormCNN(torch.nn.Module):
    def __init__(self, model, nfn):
        super().__init__()
        self.model = model
        self._nfn = nfn

    def forward(self, x):
        return self.model(self._nfn(x))


def make_loader(images, labels, batch_size):
    ds = torch.utils.data.TensorDataset(images, labels)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
