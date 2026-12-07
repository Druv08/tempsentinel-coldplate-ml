"""Shared paths, figure style and save helpers."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, 'figures')
RESULTS = os.path.join(ROOT, 'results')
TABLES = os.path.join(RESULTS, 'tables')
for _d in (FIGS, TABLES):
    os.makedirs(_d, exist_ok=True)

COL1, COL2 = 3.5, 7.16                                     # IEEE column widths (in)
BLUE, ORANGE, GREEN, GREY = '#0072B2', '#D55E00', '#009E73', '#6b6b6b'  # colour-blind safe (Okabe-Ito)
ROW_STYLE = {'U': (BLUE, 'o', 'Upstream (U)'), 'M': (ORANGE, 's', 'Middle (M)'), 'D': (GREEN, '^', 'Downstream (D)')}
ZONES = [r + c for r in 'UMD' for c in 'LCR']
SENSORS = [f'Sensor_{k}_T' for k in range(1, 10)]

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'lines.linewidth': 1.5, 'axes.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'grid.color': '#e2e2e2',
    'grid.linewidth': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42, 'figure.constrained_layout.use': True})


def save_fig(fig, name):
    """Save figures/<name>.png (300 dpi) and .pdf at the exact figure size (no timestamps, so reruns are identical)."""
    fig.savefig(os.path.join(FIGS, name + '.png'), dpi=300)
    fig.savefig(os.path.join(FIGS, name + '.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print('saved figures/' + name)


def save_table(name, text):
    """Write results/tables/<name>.tex."""
    with open(os.path.join(TABLES, name + '.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print('saved results/tables/' + name + '.tex')
