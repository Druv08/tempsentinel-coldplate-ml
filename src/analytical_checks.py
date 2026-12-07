"""Hand calculations that check the CFD is physically sensible (there is no experiment to compare with).

Checks: channel Reynolds number, pressure drop vs flow, coolant energy balance, 1-D thermal resistance stack.
Correlations: Shah & London (1978) for fully developed laminar flow in rectangular ducts.
Writes results/tables/analytical_checks.tex, results/analytical_checks.md and figures/dp_vs_flow.

The estimates are not tuned to the CFD: where an input is unknown a range is carried through instead."""
import ast
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import BLUE, COL1, GREY, ORANGE, RESULTS, ROOT, SENSORS, save_fig, save_table

# From the repository or the project notes
N_FINS = 136
W_CH, PITCH, H_FIN = 0.1e-3, 0.2e-3, 2e-3          # channel width, fin pitch, fin height (m)
L_X = 27.075e-3                                    # pocket width across the flow (m)
Z_IN, Z_OUT = (0.0, 1.5e-3), (15.075e-3, 26.075e-3)   # inlet slot and outlet opening along the flow (m)
T_BASE, K_TIM, T_IN = 2e-3, 20.0, 45.0             # baseplate thickness y 5.5-7.5 mm; TIM W/mK; inlet degC
Y_BASE = (5.5e-3, 7.5e-3)
# ASSUMED (base model not in the repository); (low, central, high)
RHO, MU, CP, K_W = 990.2, 5.96e-4, 4180.0, 0.637   # water at 45 degC, constant properties
K_CU = 390.0
T_TIM = (50e-6, 100e-6, 200e-6)                    # TIM thickness
A_GPU = 388e-6                                     # GPU footprint, see die_area()
K_MINOR = 0.5 + 1.0 + 0.7 + 2 * 1.2                # contraction, expansion, entrance development, two 90-degree turns


def sensor_height():
    """Mid-height of the sensors, read from the generator (which cannot be imported without the base model)."""
    with open(os.path.join(ROOT, 'generator', 'make_ds_lib.py')) as f:
        return sum(ast.literal_eval(re.search(r'^SY = (.*)$', f.read(), re.M).group(1))) / 2


def die_area(total=837.4, t=(0.5, 0.775, 1.2)):
    """GPU footprint (mm2) from the total surface area in the reports, if the die is square and t mm thick."""
    return [(-t_ + np.sqrt(t_ ** 2 + total / 2)) ** 2 for t_ in t]


def channel(lpm, w=W_CH, mu=MU):
    """Mean flow in the channels: velocity, hydraulic diameter, Reynolds number, aspect ratio."""
    V = lpm / 60000 / ((N_FINS - 1) * w * H_FIN); Dh = 2 * w * H_FIN / (w + H_FIN)
    return V, Dh, RHO * V * Dh / mu, w / H_FIN


def f_re(a):
    """Fanning f.Re, rectangular duct (Shah & London)."""
    return 24 * (1 - 1.3553 * a + 1.9467 * a ** 2 - 1.7012 * a ** 3 + 0.9564 * a ** 4 - 0.2537 * a ** 5)


def nusselt(a):
    """Nu_H1, rectangular duct (Shah & London)."""
    return 8.235 * (1 - 2.0421 * a + 3.0853 * a ** 2 - 2.4765 * a ** 3 + 1.0578 * a ** 4 - 0.1861 * a ** 5)


def dp_hand(lpm, L, w=W_CH, mu=MU):
    """Pressure drop (Pa): (channel friction over length L, minor losses)."""
    V, Dh, _, a = channel(lpm, w, mu)
    return 2 * f_re(a) * mu * V * L / Dh ** 2, K_MINOR * 0.5 * RHO * V ** 2


def bulk_rise(P, lpm):
    return P / (RHO * lpm / 60000 * CP)


def stack(P_gpu, t_tim, A=A_GPU):
    """Thermal resistances under the GPU (K/W): TIM, copper base, convection; plus h, fin efficiency."""
    _, Dh, _, a = channel(1)
    h = nusselt(a) * K_W / Dh
    mH = np.sqrt(2 * h / (K_CU * (PITCH - W_CH))) * H_FIN
    eta = np.tanh(mH) / mH
    wetted = (W_CH + 2 * eta * H_FIN) / PITCH       # effective wetted area per unit base area
    return dict(tim=t_tim / (K_TIM * A), cu=T_BASE / (K_CU * A), conv=1 / (h * wetted * A)), h, eta


def fig_dp(c, slope, a, b):
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    q = np.linspace(0, 0.85, 50)
    ax.plot(q, slope * q / 1000, c=BLUE, label=f'Linear fit: {slope / 1000:.2f} kPa per L/min')
    ax.plot(q, (a * q + b * q ** 2) / 1000, c=GREY, ls='--', lw=1, label=r'Fit with $Q^2$ term')
    ax.scatter(c.flow_lpm, c.dP / 1000, s=22, c=ORANGE, edgecolors='white', linewidths=0.5, zorder=3, label=f'CFD, clean runs (n={len(c)})')
    ax.set(xlabel='Flow rate (L/min)', ylabel='Pressure drop (kPa)', xlim=(0, 0.85), ylim=(0, None))
    ax.grid(True); ax.legend(loc='upper left')
    save_fig(fig, 'dp_vs_flow')


def main():
    d = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'all_runs.csv'))
    v1, v3 = (d[d.id.str.startswith(k)].iloc[0] for k in ('V1', 'V3'))
    c = d[(d.blocked == 0) & d.id.str.match('D|V1')]     # same mesh and iterations; V2-V4 repeat V1's conditions
    Q, P = v1.flow_lpm, v1.GPU_W + v1.HBM7_W + v1.HBM8_W
    pdiff = lambda hand, cfd: f'{100 * (hand / cfd - 1):+.0f}\\,\\%'.replace('+', '$+$').replace('-', '$-$')

    # 1 Reynolds
    V, Dh, Re, _ = channel(Q)
    Re_max = channel(c.flow_lpm.max())[2]; Re_hi = channel(d.flow_lpm.max())[2]
    slot_dh = 2 * L_X * 1.5e-3 / (L_X + 1.5e-3); Re_slot = RHO * (d.flow_lpm.max() / 60000 / (L_X * 1.5e-3)) * slot_dh / MU

    # 2 pressure drop
    q, dp = c.flow_lpm.values, c.dP.values
    slope = (q @ dp) / (q @ q); r2 = 1 - ((dp - slope * q) ** 2).sum() / ((dp - dp.mean()) ** 2).sum()
    b, a = np.polyfit(q, dp / q, 1)                       # dP/Q = a + bQ
    r = dp / q; spread = 100 * (r.max() / r.min() - 1); quad = 100 * b * Q / (a + b * Q)
    fig_dp(c, slope, a, b)
    Ls = (Z_OUT[0] - sum(Z_IN) / 2, (sum(Z_OUT) - sum(Z_IN)) / 2)   # slot centre to outlet edge / to outlet centre
    hand = [sum(dp_hand(Q, L)) for L in Ls]
    w_alt = (L_X - (N_FINS - 1) * PITCH)                  # fin thickness if 136 fins at exactly 0.2 mm pitch fill the pocket
    wide = [sum(dp_hand(Q, L, w=PITCH - w_alt)) for L in Ls]; thick = [sum(dp_hand(Q, L, mu=1.0e-3)) for L in Ls]

    # 3 energy balance
    rise = bulk_rise(P, Q); cr = bulk_rise(c.GPU_W + c.HBM7_W + c.HBM8_W, c.flow_lpm)
    frac = (c.Outlet_T - T_IN) / cr

    # 4 resistance stack (GPU power through the GPU footprint; half the bulk rise as the fluid term)
    S = {t: stack(v1.GPU_W, t) for t in T_TIM}
    tot = {t: sum(S[t][0].values()) * v1.GPU_W + rise / 2 for t in T_TIM}
    R, h, eta = S[T_TIM[1]]; t_mid = tot[T_TIM[1]]
    part = {**{k: x * v1.GPU_W for k, x in R.items()}, 'fluid': rise / 2}; share = {k: 100 * x / t_mid for k, x in part.items()}
    gmean, gmax = v1.GPU2_Tmean - T_IN, v1.GPU2_Tmax - T_IN
    # split at sensor height: from there to the coolant the unknown TIM plays no part
    f_up = (Y_BASE[1] - sensor_height()) / T_BASE
    base_hand = (f_up * R['cu'] + R['conv']) * v1.GPU_W + rise / 2; base_cfd = v1[SENSORS].astype(float).mean() - T_IN
    chip_hand, chip_cfd = [tot[t] - base_hand for t in T_TIM], gmean - base_cfd

    rows = [
        ('Channel Reynolds number', f'{Re:.0f} (max.\\ {Re_hi:.0f})', 'laminar model', '--', f'Far below 2300; inlet slot at most {Re_slot:.0f}'),
        (r'$\Delta p$ vs.\ flow', r'$\Delta p\propto Q$', f'$R^2={r2:.4f}$', '--', f'$\\Delta p/Q$ rises {spread:.1f}\\,\\%: small inertial term'),
        (r'$\Delta p$ (Pa)', f'{hand[0]:.0f}--{hand[1]:.0f}', f'{v1.dP:.0f}', f'{pdiff(hand[0], v1.dP)} to {pdiff(hand[1], v1.dP)}', 'Range: flow length 14.3--19.8\\,mm'),
        ('Coolant rise (K)', f'{rise:.1f}', f'{v1.Outlet_T - T_IN:.1f} (fine: {v3.Outlet_T - T_IN:.1f})', pdiff(rise, v1.Outlet_T - T_IN), 'CFD value is an area mean; not a valid check'),
        (r'Baseplate mean $-T_\mathrm{in}$ (K)', f'{base_hand:.1f}', f'{base_cfd:.1f}', pdiff(base_hand, base_cfd), 'Mean of 9 sensors; needs no TIM data'),
        (r'GPU mean $-T_\mathrm{in}$ (K)', f'{t_mid:.1f} ({tot[T_TIM[0]]:.1f}--{tot[T_TIM[2]]:.1f})', f'{gmean:.1f}', pdiff(t_mid, gmean), r'TIM 100\,\textmu m (50--200) assumed'),
        (r'GPU max $-T_\mathrm{in}$ (K)', f'{t_mid:.1f}', f'{gmax:.1f}', pdiff(t_mid, gmax), '1-D stack cannot capture hot spots')]
    save_table('analytical_checks', '\n'.join([
        '% generated by src/analytical_checks.py; needs \\usepackage{booktabs,textcomp}', r'\begin{table*}[t]', r'\centering',
        rf'\caption{{Hand calculations against CFD at the nominal clean condition (V1: {Q}\,L/min, {P:.1f}\,W). Difference is hand relative to CFD.}}', r'\label{tab:analytical}', r'\footnotesize', r'\begin{tabular}{lllll}', r'\toprule',
        r'Check & Hand estimate & CFD & Difference & Comment \\', r'\midrule', *[' & '.join(x) + r' \\' for x in rows],
        r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']))

    md = f'''# Analytical checks

Nominal condition: run V1, {Q} L/min, {P:.1f} W, clean plate. Generated by `src/analytical_checks.py`.

## Text for the Verification section

No experimental data were available, so the CFD was checked against hand calculations.
The channel Reynolds number is {Re:.0f} at the nominal flow and at most {Re_hi:.0f} over all runs, far below 2300, which supports the laminar model.
Over {len(c)} clean runs the pressure drop is nearly proportional to flow (line through the origin, R² = {r2:.4f}). The ratio Δp/Q rises by {spread:.1f} % from {q.min():.2f} to {q.max():.2f} L/min, consistent with a small inertial loss of about {quad:.0f} % at nominal flow.
Fully developed laminar theory with textbook minor losses gives {hand[0] / 1000:.1f}–{hand[1] / 1000:.1f} kPa for flow lengths of {Ls[0] * 1000:.1f}–{Ls[1] * 1000:.1f} mm, against {v1.dP / 1000:.1f} kPa in the CFD. Agreement is within a factor of two. The estimate omits manifold, impingement and three-dimensional turning losses, so it would be expected to fall below the CFD; that it lies above points to uncertainty in the assumed channel width, flow length and viscosity, and to the CFD mesh (the fine mesh gives {v3.dP / 1000:.1f} kPa).
The energy balance gives a bulk coolant rise of {rise:.1f} K (outlet {T_IN + rise:.1f} °C). The reported outlet temperature is an area average over an opening that includes fluid at exactly the inlet temperature, which suggests backflow. It shows a rise of only {v1.Outlet_T - T_IN:.1f} K ({v3.Outlet_T - T_IN:.1f} K on the fine mesh) and cannot confirm the energy balance.
A one-dimensional resistance stack predicts a mean GPU rise of {t_mid:.1f} K above the inlet, against {gmean:.1f} K in the CFD ({100 * (t_mid / gmean - 1):+.0f} %). Its shares are coolant heating {share['fluid']:.0f} %, TIM {share['tim']:.0f} %, copper base {share['cu']:.0f} % and convection {share['conv']:.0f} %.
From the coolant to the baseplate sensors, which does not involve the TIM, the estimate is {base_hand:.1f} K against {base_cfd:.1f} K ({100 * (base_hand / base_cfd - 1):+.0f} %). The other {chip_cfd - chip_hand[1]:.1f} K of the {gmean - t_mid:.1f} K gap lies between chip and sensors, where the TIM thickness is unknown and conduction inside the die is ignored.
The stack cannot reproduce the GPU maximum ({gmax:.1f} K above inlet), because it spreads the power evenly while the CFD applies many separate heat sources and the GPU temperature ranges from 46 to 96 °C.

## Limits of these checks

- A linear Δp–Q curve does not prove that the real flow is laminar: the CFD was run with a laminar model. The Reynolds number is the evidence.
- The energy balance is **not** confirmed by the available outputs. A mass-flow-weighted outlet temperature, or the inlet/outlet heat balance, from Icepak would settle it.
- Comparison with published stacks should use shares, not K/W, because die sizes differ. Convection is {100 * R['conv'] / sum(R.values()):.0f} % of the three resistances here, or {share['conv'] + share['fluid']:.0f} % of the total rise if coolant heating is counted with it. He & Tang's figure (about 0.8 of 1.6 °C/W, i.e. 50 %) is quoted from project notes; check in the paper which definition they use before comparing.

## Assumptions (the base model is not in the repository)

| Quantity | Value used | Basis and effect |
|---|---|---|
| Nominal flow | {Q} L/min | Title of run V1; not 0.65 L/min |
| Water | 45 °C, constant: {RHO} kg/m³, {MU:.2e} Pa·s, {CP:.0f} J/kgK, {K_W} W/mK | Constant viscosity is supported by the data (clean Δp does not depend on power); its value is assumed. At 1.0e-3 Pa·s (20 °C water) Δp would be {thick[0] / 1000:.1f}–{thick[1] / 1000:.1f} kPa |
| Channels | {N_FINS - 1}, each {W_CH * 1e3:.1f} × {H_FIN * 1e3:.0f} mm, no bypass over the fins | Project notes. 136 fins at exactly 0.2 mm pitch would leave {(PITCH - w_alt) * 1e3:.3f} mm channels, giving {wide[0] / 1000:.1f}–{wide[1] / 1000:.1f} kPa |
| Flow length | {Ls[0] * 1000:.1f}–{Ls[1] * 1000:.1f} mm | Slot centre to the near edge / centre of the outlet opening |
| Minor losses | K = {K_MINOR:.1f} | Contraction 0.5, expansion 1.0, entrance 0.7, two turns 1.2 each |
| TIM thickness | 100 µm (50–200) | Unknown; GPU mean estimate {tot[T_TIM[0]]:.1f}–{tot[T_TIM[2]]:.1f} K |
| GPU footprint | {A_GPU * 1e6:.0f} mm² | From the reported surface area 837.4 mm², square die 0.5–1.2 mm thick ({die_area()[2]:.0f}–{die_area()[0]:.0f} mm²) |
| Copper | {K_CU:.0f} W/mK | Rolled copper; value not in the repository |
| Heat path | GPU power straight up, no spreading, adiabatic elsewhere; conduction inside the die ignored | Standard 1-D stack |
| Convection | Nu = {nusselt(W_CH / H_FIN):.2f}, h = {h / 1000:.1f} kW/m²K, fin efficiency {eta:.2f} | Fully developed, all walls heated (Shah & London H1) |
'''
    with open(os.path.join(RESULTS, 'analytical_checks.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(md)
    print('saved results/analytical_checks.md\n')
    for x in rows: print(' | '.join(x))
    print(f'\nslope {slope:.0f}, a {a:.0f}, b {b:.0f}, V {V:.3f} m/s, Dh {Dh * 1e3:.4f} mm; outlet/bulk rise ratio {frac.min():.2f}-{frac.max():.2f}')
    print('resistances K/W', {k: round(x, 4) for k, x in R.items()}, 'share %', {k: round(x) for k, x in share.items()})
    print(f'chip to baseplate: hand {chip_hand[0]:.1f}-{chip_hand[2]:.1f} K, CFD {chip_cfd:.1f} K; die area {np.round(die_area())}')


if __name__ == '__main__':
    main()
