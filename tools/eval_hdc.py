import torch


@torch.no_grad()
def eval_hdc(prototypes, projector, ae, loader, num_classes: int, device):
    
    correct = torch.zeros(num_classes, dtype=torch.float64)
    total = torch.zeros(num_classes, dtype=torch.float64)

    eps = 1e-8
    proto_norm = prototypes / (prototypes.norm(dim=1, keepdim=True) + eps)

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        z = ae.encode(x)
        hv = projector.encode(z)
        hv = hv / (hv.norm(dim=1, keepdim=True) + eps)

        scores = hv @ proto_norm.t()
        pred = scores.argmax(dim=1)

        total += torch.bincount(y, minlength=num_classes).cpu().to(torch.float64)
        correct_mask = (pred == y).to(torch.float32)
        correct += torch.bincount(y, weights=correct_mask, minlength=num_classes).cpu().to(torch.float64)

    per_class = torch.where(total > 0, 100.0 * correct / total, torch.zeros_like(total))
    overall = (100.0 * correct.sum() / total.sum()) if total.sum() > 0 else torch.tensor(0.0)

    return per_class.tolist(), float(overall.item())