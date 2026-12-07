"""ML result figures. Run after train_eval.py (and extra_experiments.py, which adds the
noise-augmented model to the noise figure)."""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import train_eval as te
from common import BLUE, COL1, COL2, GREY, ORANGE, RESULTS, ZONES, save_fig

LABELS = ['none'] + ZONES


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def raw_vs_physics(R):
    """(a) Raw-feature ML vs physics-informed residuals (linear classifiers), CV and test."""
    m = {r['features']: r for r in R['main'] if r['model'] == 'linear'}
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3))
    for ax, (key, title) in zip(axs, [('detect_bacc', 'Detection: balanced accuracy'), ('zone_acc', 'Localisation: zone accuracy'),
                                      ('sev_mae', 'Severity: MAE (lower is better)')]):
        for i, (feat, col, lab) in enumerate([('raw', '#b5b5b5', 'Raw features'), ('residual', BLUE, 'Physics-informed')]):
            v = [m[feat]['cv_' + key], m[feat]['test_' + key]]
            b = ax.bar(np.arange(2) + (i - 0.5) * 0.36, v, 0.34, color=col, label=lab)
            ax.bar_label(b, fmt='%.3f' if key == 'sev_mae' else '%.2f', padding=1)
        ax.set_title(title); ax.set_xticks([0, 1], ['CV', 'Test']); ax.grid(True, axis='y'); ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 0.1 if key == 'sev_mae' else 1.1)
        if key != 'sev_mae': ax.set_yticks(np.arange(0, 1.01, 0.2))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=2)
    save_fig(fig, 'raw_vs_physics')


def confusion(true, pred, name):
    """(b) Zone confusion matrix (counts)."""
    M = confusion_matrix(true, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(COL1, 3.3))
    ax.imshow(M, cmap='Blues', vmax=max(M.max(), 1) * 1.15)
    for i, j in zip(*np.nonzero(M)):
        ax.text(j, i, M[i, j], ha='center', va='center', color='white' if M[i, j] > M.max() * 0.6 else 'black')
    ax.set_xticks(range(10), LABELS); ax.set_yticks(range(10), LABELS)
    ax.set_xticks(np.arange(-.5, 10), minor=True); ax.set_yticks(np.arange(-.5, 10), minor=True)
    ax.grid(True, which='minor'); ax.tick_params(which='both', length=0); ax.spines[:].set_visible(False)
    ax.set(xlabel='Predicted zone', ylabel='True zone')
    save_fig(fig, name)
    print(f'  {name}: {np.trace(M)}/{M.sum()} correct')


def severity_parity(oof, test_true, test_pred):
    """(c) Predicted vs true severity."""
    b = oof.blocked == 1
    fig, ax = plt.subplots(figsize=(COL1, 3.2))
    x = np.array([0.15, 0.85])
    ax.plot(x, x, c='black', lw=0.8)
    for s in (-0.1, 0.1): ax.plot(x, x + s, c=GREY, lw=0.8, ls='--', label='±0.1' if s > 0 else None)
    ax.scatter(oof.severity[b], oof.pred_severity[b], s=24, facecolors='none', edgecolors=BLUE, linewidths=1, label=f'CV out-of-fold (n={b.sum()})')
    ax.scatter(test_true, test_pred, s=30, marker='D', c=ORANGE, edgecolors='white', linewidths=0.5, label=f'Hidden test (n={len(test_true)})', zorder=3)
    ax.set(xlim=x, ylim=x, aspect='equal', xlabel='True severity', ylabel='Predicted severity')
    ax.grid(True); ax.legend(loc='upper left', handletextpad=0.4)
    save_fig(fig, 'severity_parity')


def sparse_sensors(R):
    """(d) Accuracy vs number of sensors (subsets chosen by CV on the training runs)."""
    s = R['sparse']; n = [r['n_sensors'] for r in s]
    fig, ax = plt.subplots(figsize=(COL1, 2.7))
    for key, col, mk, lab in [('zone', BLUE, 'o', 'Zone'), ('detect', ORANGE, 's', 'Detection (balanced)')]:
        ax.plot(n, [r['cv_' + key] for r in s], c=col, marker=mk, ms=4.5, label=lab + ', CV')
        ax.plot(n, [r['test_' + key] for r in s], c=col, marker=mk, ms=4.5, mfc='white', ls='--', label=lab + ', test')
    ax.set(xlabel='Number of temperature sensors (plus Δp)', ylabel='Accuracy', ylim=(0.4, 1.02)); ax.set_xticks(range(1, 10))
    ax.grid(True); ax.legend(loc='lower right')
    save_fig(fig, 'sparse_sensors')


def noise_robustness(R):
    """(e) Accuracy vs sensor noise; adds CV curves and the noise-augmented model once extra_experiments.py has run."""
    path = os.path.join(RESULTS, 'extra_experiments.json')
    E = load('extra_experiments.json')['noise'] if os.path.exists(path) else None
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.7), sharey=True)
    for ax, key, title in [(axs[0], 'detect_bacc', 'Detection (balanced accuracy)'), (axs[1], 'zone_acc', 'Localisation (zone accuracy)')]:
        if E is None:
            ax.plot([r['noise_C'] for r in R['noise']], [r[key] for r in R['noise']], c=GREY, marker='o', ms=4.5, label='Standard, test')
        else:
            sel = E['selected_sigma']
            for tag, col, mk, lab in [('standard', GREY, 'o', 'Standard'), (f'aug_{sel}', BLUE, 's', f'Noise-augmented ({sel} °C)')]:
                for split, ls, fc in [('cv', '-', col), ('test', '--', 'white')]:
                    r = [q for q in E['curves'] if q['model'] == tag]
                    ax.plot([q['noise_C'] for q in r], [q[f'{split}_{key}'] for q in r], c=col, ls=ls, marker=mk, ms=4.5, mfc=fc, label=f'{lab}, {split.upper() if split == "cv" else split}')
        ax.set(title=title, xlabel='Sensor noise, standard deviation (°C)', ylim=(0.2, 1.02)); ax.set_xticks([0, 0.1, 0.25, 0.5, 1.0], ['0', '0.1', '0.25', '0.5', '1.0']); ax.grid(True)
    axs[0].set_ylabel('Accuracy')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=2)
    save_fig(fig, 'noise_robustness')


if __name__ == '__main__':
    R = load('ml_results.json')
    raw_vs_physics(R)
    oof = te.out_of_fold(te.train)
    _, pz, ps = te.fit_predict(te.train, te.test)
    confusion(te.test.zone, pz, 'confusion_test')
    confusion(oof.zone, oof.pred_zone, 'confusion_cv')
    severity_parity(oof, te.test.severity[te.test.blocked == 1], ps)
    sparse_sensors(R)
    noise_robustness(R)
