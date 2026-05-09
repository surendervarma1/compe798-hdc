import os
import sys
import csv

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    HAS_XLSX = True
except ImportError:
    HAS_XLSX = False


CKPT_DIR = "checkpoints"
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = {
    'mnist':    {'label': 'MNIST + LeNet',      'bufs': [50, 200, 500], 'ks': [1, 2, 4]},
    'cifar10':  {'label': 'CIFAR-10 + ResNet8', 'bufs': [50, 200, 500], 'ks': [1, 2, 4]},
    'cifar100': {'label': 'CIFAR-100 + ResNet8','bufs': [200, 500],     'ks': [1, 2]},
}

COLORS = {1: '#2196F3', 2: '#FF9800', 4: '#4CAF50', 8: '#E91E63'}
MARKERS = {1: 'o', 2: 's', 4: 'D', 8: '^'}


def load_results():
    results = {}
    for ds in DATASETS:
        results[ds] = {}
        cfg = DATASETS[ds]
        for buf in cfg['bufs']:
            for k in cfg['ks']:
                tag = "{}_buf{}_k{}".format(ds, buf, k)
                path = os.path.join(CKPT_DIR, "sweep_{}.pth".format(tag))
                if os.path.exists(path):
                    d = torch.load(path, map_location='cpu')
                    results[ds][(buf, k)] = {
                        'train': float(d.get('train_accuracy', 0)),
                        'valid': float(d.get('valid_accuracy', 0)),
                        'test':  float(d.get('test_accuracy', 0)),
                        'latent_dim': int(d.get('latent_dim', 1024)),
                    }
    return results


def plot_accuracy_vs_buffer(results, ds, metric='test'):
    cfg = DATASETS[ds]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in cfg['ks']:
        xs, ys = [], []
        for buf in cfg['bufs']:
            if (buf, k) in results[ds]:
                xs.append(buf)
                ys.append(results[ds][(buf, k)][metric])
        if xs:
            ax.plot(xs, ys, marker=MARKERS.get(k, 'o'), color=COLORS.get(k, 'gray'),
                    linewidth=2, markersize=8, label='K={}'.format(k))
            for x, y in zip(xs, ys):
                ax.annotate('{:.1f}%'.format(y), (x, y),
                            textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=8)

    ax.set_xlabel('Buffer Size (samples per class)', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('{}: Accuracy vs Buffer Size'.format(cfg['label']), fontsize=13)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'accuracy_vs_buffer_{}.png'.format(ds))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved: {}".format(out))


def plot_accuracy_vs_k(results, ds, metric='test'):
    cfg = DATASETS[ds]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for buf in cfg['bufs']:
        xs, ys = [], []
        for k in cfg['ks']:
            if (buf, k) in results[ds]:
                xs.append(k)
                ys.append(results[ds][(buf, k)][metric])
        if xs:
            ax.plot(xs, ys, marker='o', linewidth=2, markersize=8,
                    label='buf={}'.format(buf))
            for x, y in zip(xs, ys):
                ax.annotate('{:.1f}%'.format(y), (x, y),
                            textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=8)

    ax.set_xlabel('Bundle Size K (HDC compression)', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('{}: Accuracy vs HDC Bundle K'.format(cfg['label']), fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'accuracy_vs_k_{}.png'.format(ds))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved: {}".format(out))


def plot_memory_vs_accuracy(results, ds, metric='test'):
    cfg = DATASETS[ds]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in cfg['ks']:
        xs_mem, ys_acc = [], []
        for buf in cfg['bufs']:
            if (buf, k) in results[ds]:
                r = results[ds][(buf, k)]
                latent_dim = r['latent_dim']
                num_classes = 100 if ds == 'cifar100' else 10
                n_bundles = buf // max(k, 1)
                mem_kb = n_bundles * num_classes * latent_dim * 4 / 1024.0
                xs_mem.append(mem_kb)
                ys_acc.append(r[metric])
        if xs_mem:
            ax.plot(xs_mem, ys_acc, marker=MARKERS.get(k, 'o'),
                    color=COLORS.get(k, 'gray'), linewidth=2, markersize=8,
                    label='K={}'.format(k))
            for x, y in zip(xs_mem, ys_acc):
                ax.annotate('{:.1f}%'.format(y), (x, y),
                            textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=8)

    ax.set_xlabel('Buffer Memory (KB)', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('{}: Accuracy vs Memory Footprint'.format(cfg['label']), fontsize=13)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'memory_vs_accuracy_{}.png'.format(ds))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved: {}".format(out))


def plot_combined_comparison(results, metric='test'):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, ds in enumerate(['mnist', 'cifar10', 'cifar100']):
        ax = axes[idx]
        cfg = DATASETS[ds]
        for k in cfg['ks']:
            xs, ys = [], []
            for buf in cfg['bufs']:
                if (buf, k) in results[ds]:
                    xs.append(buf)
                    ys.append(results[ds][(buf, k)][metric])
            if xs:
                ax.plot(xs, ys, marker=MARKERS.get(k, 'o'),
                        color=COLORS.get(k, 'gray'), linewidth=2,
                        markersize=7, label='K={}'.format(k))
        ax.set_xlabel('Buffer Size', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Test Accuracy (%)', fontsize=11)
        ax.set_title(cfg['label'], fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
    fig.suptitle('HDC Continual Learning: Accuracy vs Buffer Size Across Datasets',
                 fontsize=14, y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'combined_comparison.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: {}".format(out))


def export_results_table(results):
    header = ['Dataset', 'Buffer', 'K', 'LatentDim',
              'Train_Acc', 'Valid_Acc', 'Test_Acc', 'Memory_KB']
    rows = []
    for ds in ['mnist', 'cifar10', 'cifar100']:
        if ds not in results:
            continue
        num_classes = 100 if ds == 'cifar100' else 10
        for (buf, k), r in sorted(results[ds].items()):
            n_bundles = buf // max(k, 1)
            mem_kb = n_bundles * num_classes * r['latent_dim'] * 4 / 1024.0
            rows.append([ds.upper(), buf, k, r['latent_dim'],
                         round(r['train'], 2), round(r['valid'], 2),
                         round(r['test'], 2), round(mem_kb, 2)])

    csv_path = os.path.join(OUT_DIR, 'sweep_results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("Saved: {}".format(csv_path))

    if not HAS_XLSX:
        print("(openpyxl not installed - skipping xlsx export)")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Sweep Results"

    hdr_font = Font(bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="305496")
    center = Alignment(horizontal="center")

    for col_idx, name in enumerate(header, 1):
        c = ws.cell(row=1, column=col_idx, value=name)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = center

    for r_idx, row in enumerate(rows, 2):
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.alignment = center

    widths = [12, 8, 5, 10, 11, 11, 11, 12]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + i)].width = w

    xlsx_path = os.path.join(OUT_DIR, 'sweep_results.xlsx')
    wb.save(xlsx_path)
    print("Saved: {}".format(xlsx_path))


if __name__ == '__main__':
    results = load_results()
    any_data = any(bool(results[ds]) for ds in results)
    if not any_data:
        print("No checkpoint files found in {}/. Run experiments first.".format(CKPT_DIR))
        print("Expected format: {}/sweep_<dataset>_buf<B>_k<K>.pth".format(CKPT_DIR))
        sys.exit(1)

    for ds in DATASETS:
        if results[ds]:
            print("\n=== {} ({} configs found) ===".format(
                DATASETS[ds]['label'], len(results[ds])))
            plot_accuracy_vs_buffer(results, ds)
            plot_accuracy_vs_k(results, ds)
            plot_memory_vs_accuracy(results, ds)
        else:
            print("No data for {}".format(ds))

    plot_combined_comparison(results)
    export_results_table(results)
    print("\nAll plots and results saved to {}/".format(OUT_DIR))
