"""Figures for the final report. All numbers are copied from the frozen result files:
results/foundation_ext/metrics.json, results/transfer_ext/metrics.json, results/metrics.json.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
NAVY, BLUE, ORANGE, LIGHT, GREY = '#12233B', '#2F6FA8', '#C8641E', '#E9A36B', '#9AA3AD'
plt.rcParams.update({'font.family': 'Calibri', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    ax.set_xlim(-2, 102); ax.set_ylim(0, 22); ax.axis('off')
    boxes = [('Road crops', '~7 crops of 128×128 px\nalong each road', GREY),
             ('Pretrained encoder', 'CNN or ViT, frozen\n→ one vector per crop', BLUE),
             ('Flood score', 'logistic regression, or\nCLIP text similarity', ORANGE),
             ('Ranked list', 'sort all roads,\ninspect the first 20', NAVY)]
    w, gap = 21.5, 4.6
    for i, (t, s, c) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 2), w, 18, boxstyle='round,pad=0.3,rounding_size=1.5',
                                    fc='white', ec=c, lw=1.8))
        ax.text(x + w / 2, 15, t, ha='center', va='center', fontsize=10.5, weight='bold', color=c)
        ax.text(x + w / 2, 8, s, ha='center', va='center', fontsize=8.5, color='#333')
        if i < 3:
            ax.annotate('', xy=(x + w + gap - 0.4, 11), xytext=(x + w + 0.6, 11),
                        arrowprops=dict(arrowstyle='->', lw=1.4, color='#555'))
    fig.savefig(OUT / 'fig1_pipeline.png'); plt.close(fig)


def examples():
    files = [('flooded0', 'Flooded'), ('flooded3', 'Flooded'), ('clear3', 'Dry'), ('clear2', 'Dry')]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
    for ax, (f, lab) in zip(axes, files):
        ax.imshow(Image.open(HERE.parent / 'images' / f'{f}.png'))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(BLUE if lab == 'Flooded' else GREY); s.set_linewidth(3)
        ax.set_title(lab, fontsize=10, color=BLUE if lab == 'Flooded' else '#555')
    fig.savefig(OUT / 'fig2_examples.png'); plt.close(fig)


def germany():
    rows = [('Pixel-change rule (no learning)', 4, GREY), ('Random checking (expected)', 7.2, GREY),
            ('CLIP ViT-B/32, zero-shot (no labels)', 11, LIGHT),
            ('MobileNetV3 CNN + logistic regression', 15, BLUE),
            ('RemoteCLIP ViT + logistic regression', 17, ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.62)
        ax.text(v + 0.3, i, f'{v:g}', va='center', fontsize=10, weight='bold')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 20); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel('Flooded roads found in the first 20 checks (test: 233 roads, 84 flooded)')
    fig.savefig(OUT / 'fig3_germany.png'); plt.close(fig)


def labels():
    n = [16, 64, 128, 385]
    curves = [('MobileNetV3 (CNN)', [0.42, 0.59, 0.59, 0.65], BLUE, 'o'),
              ('CLIP ViT-B/32', [0.56, 0.67, 0.76, 0.78], ORANGE, 's'),
              ('RemoteCLIP ViT-B/32', [0.58, 0.69, 0.72, 0.75], LIGHT, '^'),
              ('SigLIP ViT-B/16', [0.56, 0.65, 0.71, 0.77], NAVY, 'D')]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for lab, y, c, mk in curves:
        ax.plot(n, y, marker=mk, color=c, lw=2, label=lab)
    ax.axhline(0.65, color=BLUE, ls=':', lw=1)
    ax.annotate('ViTs pass the full-data CNN\nwith only ~64 labelled roads', xy=(64, 0.67), xytext=(120, 0.44),
                fontsize=8.5, arrowprops=dict(arrowstyle='->', color='#555'))
    ax.set_xscale('log'); ax.set_xticks(n); ax.set_xticklabels(n)
    ax.set_xlabel('Labelled training roads (log scale)'); ax.set_ylabel('Test average precision')
    ax.set_ylim(0.35, 0.85); ax.legend(fontsize=8, frameon=False, loc='upper left')
    fig.savefig(OUT / 'fig4_labels.png'); plt.close(fig)


def transfer():
    methods = ['CNN +\nclassifier', 'ViT +\nclassifier', 'ViT,\nno labels']
    colors = [BLUE, ORANGE, LIGHT]
    data = {'Hurricane Idalia 2023 (Florida, drone)\n321 roads, 37 flooded': ([3, 11, 15], 2.3),
            'Valencia 2024 (Spain, satellite)\n3,966 locations, 61 flooded': ([2, 1, 0], 0.3)}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, (title, (vals, rnd)) in zip(axes, data.items()):
        ax.bar(range(3), vals, color=colors, width=0.62)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.3, str(v), ha='center', fontsize=10, weight='bold')
        ax.axhline(rnd, color='black', ls='--', lw=1, label='random checking')
        ax.set_xticks(range(3)); ax.set_xticklabels(methods, fontsize=9)
        ax.set_title(title, fontsize=9.5); ax.set_ylim(0, 20)
    axes[0].set_ylabel('Flooded roads in first 20')
    axes[1].legend(fontsize=8, frameon=False, loc='upper right')
    fig.savefig(OUT / 'fig5_transfer.png'); plt.close(fig)


def training():
    import json
    root = HERE.parent.parent / 'results'
    runs = [('Fine-tuned encoder', root / 'gpu_analysis/gpu_post/history.json', ORANGE, '-'),
            ('Frozen-encoder control', root / 'data_experiments/1356789-frozen-2026/history.json', BLUE, '--'),
            ('FloodNet pre-training + fine-tuning', root / 'data_experiments/1356821-floodnet/history.json', NAVY, '-')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for lab, f, c, ls in runs:
        h = json.load(open(f))
        ep = [e['epoch'] for e in h]
        a.plot(ep, [e['training_loss'] for e in h], color=c, ls=ls, lw=2, label=lab)
        b.plot(ep, [e['average_precision'] for e in h], color=c, ls=ls, lw=2, label=lab)
    a.set_xlabel('Epoch'); a.set_ylabel('Training loss (BCE)'); a.set_title('Training loss', fontsize=10)
    b.set_xlabel('Epoch'); b.set_ylabel('Validation AP'); b.set_title('Germany validation AP', fontsize=10)
    a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'fig6_training.png'); plt.close(fig)


if __name__ == '__main__':
    pipeline(); examples(); germany(); labels(); transfer(); training()
    print(sorted(p.name for p in OUT.iterdir()))
