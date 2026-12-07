"""Physics figures: pressure-drop rise vs severity, sensor response map, cold-plate layout.

Residuals come from the clean-plate model fitted on clean TRAINING runs only. The plots are
descriptive and show all 94 completed runs; nothing is tuned from them."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.linear_model import LinearRegression
import train_eval as te
from common import BLUE, COL1, GREY, ROW_STYLE, SENSORS, ZONES, save_fig

W, H = 27.075, 26.075                                     # fin pocket, mm (x, z)
X_ZONE = {'L': (0.5, 9), 'C': (9, 18), 'R': (18, 26.5)}
Z_ZONE = {'U': (2, 7), 'M': (8.5, 13.5), 'D': (17, 22)}
SENSOR_X, SENSOR_Z = (4.5, 13.5, 22.5), (4.5, 11, 19.5)


def dp_rise():
    """(a) dP rise over the clean prediction (%) against blockage severity."""
    d, clean = te.d, te.train[te.train.blocked == 0]
    pred = LinearRegression().fit(clean[te.BASIS], clean.dPn).predict(d[te.BASIS])
    rise = 100 * (d.dPn / pred - 1)
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    c = d.blocked == 0
    ax.scatter(d.severity[c], rise[c], s=22, marker='x', c=GREY, lw=1, label='Clean')
    for r, (col, mk, lab) in ROW_STYLE.items():
        k = d.zone.str[0].eq(r) & ~c
        ax.scatter(d.severity[k], rise[k], s=22, marker=mk, c=col, edgecolors='white', linewidths=0.5, label=lab)
    ax.set(xlabel='Blockage severity (deposit height / fin height)', ylabel='Pressure-drop rise (%)', xlim=(-0.03, 0.83))
    ax.grid(True); ax.legend(loc='upper left', handletextpad=0.2)
    save_fig(fig, 'dp_rise_vs_severity')
    for r in 'UMD':
        k = d.zone.str[0].eq(r) & ~c
        print(f'  dP rise {r}: {rise[k].min():.1f} to {rise[k].max():.1f} %')
    print(f'  dP rise clean: {rise[c].min():.1f} to {rise[c].max():.1f} %')


def response_map():
    """(b) Mean residual temperature of each sensor for each blocked zone."""
    d = te.d
    res = te.residual_feats(te.train, d, SENSORS, use_dp=False)
    M = np.array([res[(d.zone == z).values].mean(axis=0) for z in ZONES])
    n = [(d.zone == z).sum() for z in ZONES]
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(COL1, 3.2))
    im = ax.imshow(M, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(9):
        for j in range(9):
            t = f'{M[i, j]:.1f}'.replace('-0.0', '0.0').replace('-', '\u2212')
            ax.text(j, i, t, ha='center', va='center', color='white' if abs(M[i, j]) > 0.6 * lim else 'black')
    ax.set_xticks(range(9), [f'S{k}' for k in range(1, 10)])
    ax.set_yticks(range(9), [f'{z} ({k})' for z, k in zip(ZONES, n)])
    for p in (2.5, 5.5):
        ax.axhline(p, color=GREY, lw=0.8); ax.axvline(p, color=GREY, lw=0.8)
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    ax.set(xlabel='Sensor (row of 3: upstream, middle, downstream)', ylabel='Blocked zone (runs)')
    fig.colorbar(im, ax=ax, orientation='horizontal', location='top', aspect=35, pad=0.02, label='Mean residual temperature (°C)')
    save_fig(fig, 'sensor_response_map')


def layout():
    """(c) Top view of the fin pocket with zones, sensors, inlet, outlet and flow direction."""
    fig, ax = plt.subplots(figsize=(COL1, 3.45))
    ax.add_patch(Rectangle((0, 0), W, 1.5, fc='#bcdcf0', ec='none'))
    ax.add_patch(Rectangle((0, 15.075), W, H - 15.075, fc='#fbe3d3', ec='none'))
    ax.add_patch(Rectangle((0, 0), W, H, fill=False, ec='black', lw=1.2))
    for r, (z0, z1) in Z_ZONE.items():
        for c, (x0, x1) in X_ZONE.items():
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fc='white', alpha=0.6, ec='none'))
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec=GREY, lw=0.9, ls='--'))
            ax.text(x0 + 0.5, z1 - 0.4, r + c, ha='left', va='top', fontweight='bold')
    for k, (x, z) in enumerate([(x, z) for z in SENSOR_Z for x in SENSOR_X], 1):
        ax.plot(x, z, 's', ms=5, c=BLUE, mec='white', mew=0.5, label='Temperature sensor' if k == 1 else None)
        ax.text(x + 0.8, z, f'S{k}', va='center')
    ax.text(W / 2, 0.75, 'Inlet (z 0–1.5)', ha='center', va='center')
    ax.text(W / 2, 24.2, 'Outlet region (z 15.075–26.075)', ha='center', va='center')
    ax.annotate('', (29, 20), (29, 6), arrowprops=dict(arrowstyle='-|>', color='black', lw=1.3))
    ax.text(29.4, 13, 'Flow', rotation=90, ha='left', va='center')
    ax.plot([], [], ls='--', c=GREY, lw=0.9, label='Blockage zone')
    ax.set(xlim=(-0.2, 31), ylim=(-0.2, H + 0.2), aspect='equal', xlabel='x (mm)', ylabel='z (mm)')
    ax.set_xticks([0, 4.5, 9, 13.5, 18, 22.5, W], ['0', '4.5', '9', '13.5', '18', '22.5', '27.1'])
    ax.set_yticks([0, 5, 10, 15, 20, 25]); ax.spines[['left', 'bottom']].set_visible(False)
    fig.legend(loc='outside upper center', ncol=2)
    save_fig(fig, 'layout')


if __name__ == '__main__':
    dp_rise(); response_map(); layout()
