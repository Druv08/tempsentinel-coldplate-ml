"""Hand calculations that check the CFD is physically sensible (there is no experiment to compare with).

Checks: channel Reynolds number, pressure drop vs flow, mesh convergence (GCI), coolant energy balance, 1-D thermal
resistance stack. Geometry, materials and mesh settings come from a private JSON file that is not in the repository; the
environment variable TEMPSENTINEL_MODEL_PARAMS gives its path.
Correlations: Shah & London (1978), laminar flow in rectangular ducts. GCI: Celik et al. (2008), after Roache.
Writes results/analytical_checks.md, results/tables/{analytical_checks,mesh_convergence}.tex and figures/dp_vs_flow.

To rebuild that file from the Icepak models (also not in the repository):
    python src/analytical_checks.py --extract <folder with TS_V1_pilot_medium.tzr, TS_V2_coarse.tzr, TS_V3_fine.tzr>"""
import ast
import json
import os
import re
import sys
import tarfile
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import BLUE, COL1, GREY, ORANGE, RESULTS, ROOT, SENSORS, save_fig, save_table

ENV = 'TEMPSENTINEL_MODEL_PARAMS'
# Textbook loss coefficients on channel velocity head; entrance development is handled separately (f_app_re)
K_MINOR = 0.5 + 1.0 + 2 * 1.2                             # contraction, expansion, two 90-degree turns


# ---------- reading the Icepak models ----------
def params_path(must_exist=True):
    """Path of the private model-parameter file, from the environment; exits with a clear message if unusable."""
    p = os.environ.get(ENV, '').strip()
    if not p:
        sys.exit(f'ERROR: {ENV} is not set. Set it to the full path of model_params.json, which is private and not in the repository.')
    if must_exist and not os.path.isfile(p):
        sys.exit(f'ERROR: {ENV} points to a file that does not exist: {p}')
    return p


def extract(folder):
    """Read V1-V3 .tzr files in memory (nothing is unpacked or changed) -> private parameter file. Lengths in mm."""
    target = params_path(must_exist=False)
    if os.path.normcase(os.path.realpath(target)).startswith(os.path.normcase(os.path.realpath(ROOT)) + os.sep):
        sys.exit(f'ERROR: {ENV} must point outside the repository.')
    T = {}
    for k, n in (('V1', 'V1_pilot_medium'), ('V2', 'V2_coarse'), ('V3', 'V3_fine')):
        with tarfile.open(os.path.join(folder, f'TS_{n}.tzr'), 'r:gz') as t:
            T[k] = {m.name.split('/')[-1]: t.extractfile(m).read().decode('latin-1').replace('\r', '') for m in t.getmembers() if m.isfile()}
    assert T['V1']['model'] == T['V2']['model'] == T['V3']['model'], 'V1-V3 geometry differs'
    M, prob = T['V1']['model'], T['V1']['problem']
    obj = {(x[1], x[2]): x[3] for x in re.finditer(r'^object (\S+) (\S+)\n(.*?)^end object', M, re.M | re.S)}

    def box(kind, name):
        return [round(1000 * float(v), 5) for v in re.search(r'point1 \{(\S+) (\S+) (\S+)\} point2 \{(\S+) (\S+) (\S+)\}', obj[kind, name]).groups()]

    def size(kind, name):
        b = box(kind, name); return [round(b[i + 3] - b[i], 5) for i in range(3)]

    num = lambda text, key: float(re.search(rf'\b{key} (\S+)', text).group(1))
    mat = lambda n: num(obj['material', n], 'solid_conductivity_constant')
    of = lambda n: re.search(r'solid_material (\S+)', obj['block', n]).group(1)
    layer = lambda n: dict(thickness=size('block', n)[1], k=mat(of(n)), material=of(n))
    fins = sorted(box('block', n) for k, n in obj if n.startswith('Fin_'))
    common = lambda v: Counter(round(x, 4) for x in v).most_common(1)[0][0]
    src = [(box('source', n), num(obj['source', n], 'temp_total')) for k, n in obj if k == 'source' and n.startswith('GPU2')]
    area = [(b[3] - b[0]) * (b[5] - b[2]) for b, _ in src]
    w = obj['material', re.search(r'set default_fluid_material (\S+)', prob).group(1)]
    mesh = lambda p: dict(max_size_mm={a: num(p, f'grid_size_{a}') for a in 'xyz'}, min_cells_in_gap=int(num(p, 'min_elements_gap')), cells=None)
    out = dict(
        source='Icepak models TS_V1_pilot_medium, TS_V2_coarse, TS_V3_fine (.tzr, not in the repository); lengths in mm, SI otherwise',
        fins=dict(count=len(fins), channels=len(fins) - 1, fin_width=common(f[3] - f[0] for f in fins), channel_width=common(b[0] - a[3] for a, b in zip(fins, fins[1:])),
                  pitch=common(b[0] - a[0] for a, b in zip(fins[1:], fins[2:])), height=round(fins[0][4] - fins[0][1], 5), length=round(fins[0][5] - fins[0][2], 5),
                  k=mat(of('Fin_1') if ('block', 'Fin_1') in obj else of(next(n for k, n in obj if n.startswith('Fin_')))), bypass_under_gasket=round(box('block', 'Gasket')[1] - fins[0][4], 5)),
        gasket=dict(flow_length=size('block', 'Gasket')[2]),
        inlet=dict(size_xz=[size('opening', 'Inlet')[i] for i in (0, 2)], velocity_y=num(obj['opening', 'Inlet'], 'yanglef')),
        outlet=dict(size_xz=[size('opening', 'Outlet')[i] for i in (0, 2)], type='free opening', static_gauge_pressure=num(obj['opening', 'Outlet'], 'free_press_static')),
        stack=dict(GPU2=dict(footprint_xz=[size('block', 'GPU2')[i] for i in (0, 2)], **layer('GPU2')), HBM7=dict(footprint_xz=[size('block', 'HBM7')[i] for i in (0, 2)], **layer('HBM7')),
                   HBM8=dict(footprint_xz=[size('block', 'HBM8')[i] for i in (0, 2)], **layer('HBM8')), TIM=dict(footprint_xz=[size('block', 'TIM')[i] for i in (0, 2)], **layer('TIM')),
                   baseplate=dict(y=[box('block', 'Baseplate')[i] for i in (1, 4)], **layer('Baseplate')),
                   fill=dict(k=mat('Fill_lowk'), note='fills the gaps beside the dies and the TIM; only the TIM lies between a die and the baseplate')),
        gpu_power=dict(total_W=round(sum(p for _, p in src), 3), sources=len(src), heated_area_mm2=round(sum(area), 3), peak_W_per_mm2=round(max(p / a for (_, p), a in zip(src, area)), 4)),
        water=dict(name=re.search(r'set default_fluid_material (\S+)', prob).group(1), density=num(w, 'fluid_density'), viscosity=num(w, 'fluid_viscosity_constant'),
                   cp=num(w, 'fluid_sp_heat_constant'), k=num(w, 'fluid_conductivity_constant'), temperature_dependent=False),
        ambient=dict(temperature_C=num(prob, 'set problem_temp'), gravity_on=bool(num(prob, 'set problem_gravity')), turbulent=bool(num(prob, 'set problem_turbulent'))),
        mesh={k: mesh(T[k]['problem']) for k in T})
    # the only logged count: meshing log of V1 in Ansys Electronics Desktop 2025 R2 next to the .tzr files
    for d, _, fs in os.walk(folder):
        for f in fs:
            if f.endswith('.profile'):
                n = set(re.findall(r"Total Cells\\', (\d+)", open(os.path.join(d, f), encoding='latin-1').read()))
                if len(n) == 1 and 'V1' in d: out['mesh']['V1']['cells'] = int(n.pop())
    out['mesh']['cells_note'] = 'V1 from the Electronics Desktop 2025 R2 meshing log (the runs were solved in Icepak 2024 R1); V2 and V3 counts not available'
    with open(target, 'w', newline='\n') as f:
        json.dump(out, f, indent=1)
    print('saved', target)


def sensor_height():
    """Mid-height of the sensors (m), read from the generator (which cannot be imported without the base model)."""
    with open(os.path.join(ROOT, 'generator', 'make_ds_lib.py')) as f:
        return sum(ast.literal_eval(re.search(r'^SY = (.*)$', f.read(), re.M).group(1))) / 2


# ---------- correlations ----------
def f_re(a):
    """Fanning f.Re, fully developed, rectangular duct of aspect ratio a (Shah & London)."""
    return 24 * (1 - 1.3553 * a + 1.9467 * a ** 2 - 1.7012 * a ** 3 + 0.9564 * a ** 4 - 0.2537 * a ** 5)


def f_app_re(a, x):
    """Apparent f.Re including the hydrodynamic entrance, x = L / (Dh Re) (Shah 1978 form; constant C between plates and a = 0.2)."""
    K = 0.6796 + 1.2197 * a + 3.3089 * a ** 2 - 9.5921 * a ** 3
    s = 3.44 / np.sqrt(x)
    return s + (f_re(a) + K / (4 * x) - s) / (1 + 2.9e-5 / x ** 2)


def nusselt(a):
    """Nu_H1, fully developed, all walls heated (Shah & London)."""
    return 8.235 * (1 - 2.0421 * a + 3.0853 * a ** 2 - 2.4765 * a ** 3 + 1.0578 * a ** 4 - 0.1861 * a ** 5)


def gci(coarse, medium, fine, r32, r21):
    """Observed order, Richardson value and GCI (fractions of the value) on the medium and fine mesh (Celik et al. 2008)."""
    e32, e21 = coarse - medium, medium - fine
    if e32 * e21 <= 0: return None                         # not monotonic
    p = 2.0
    for _ in range(500):
        p = 0.5 * p + 0.5 * abs(np.log(e32 / e21) + np.log((r21 ** p - 1) / (r32 ** p - 1))) / np.log(r21)
    return dict(p=p, extrapolated=fine - e21 / (r21 ** p - 1), gci_medium=1.25 * abs(e32 / medium) / (r32 ** p - 1),
                gci_fine=1.25 * abs(e21 / fine) / (r21 ** p - 1))


def gap_theory(n):
    """dP / exact dP for laminar flow between plates with n uniform second-order cells across the gap."""
    return 1 / (1 + 2 / n ** 2)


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
    with open(params_path()) as f:
        m = json.load(f)
    d = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'all_runs.csv'))
    v1, v2, v3 = (d[d.id.str.startswith(k)].iloc[0] for k in ('V1', 'V2', 'V3'))
    c = d[(d.blocked == 0) & d.id.str.match('D|V1')]     # same mesh and iterations; V2-V4 repeat V1's conditions
    Q, P, T_in = v1.flow_lpm, v1.GPU_W + v1.HBM7_W + v1.HBM8_W, m['ambient']['temperature_C']
    pc = lambda hand, cfd: f'{100 * (hand / cfd - 1):+.0f}'
    tex = lambda s: s.replace('+', '$+$').replace('-', '$-$') + r'\,\%'

    # 1 channel flow
    F, W = m['fins'], m['water']; w, H, L = F['channel_width'] / 1e3, F['height'] / 1e3, m['gasket']['flow_length'] / 1e3
    rho, mu = W['density'], W['viscosity']
    a = w / H; Dh = 2 * w * H / (w + H)
    vel = lambda lpm: lpm / 60000 / (F['channels'] * w * H)
    V = vel(Q); Re = rho * V * Dh / mu; Re_hi = rho * vel(d.flow_lpm.max()) * Dh / mu
    sx, sz = (s / 1e3 for s in m['inlet']['size_xz']); assert abs(-m['inlet']['velocity_y'] * sx * sz * 60000 - Q) < 1e-3, 'V1 flow differs from the model'
    Re_slot = rho * d.flow_lpm.max() / 60000 / (sx * sz) * (2 * sx * sz / (sx + sz)) / mu

    # 2 pressure drop
    q, dp = c.flow_lpm.values, c.dP.values
    slope = (q @ dp) / (q @ q); r2 = 1 - ((dp - slope * q) ** 2).sum() / ((dp - dp.mean()) ** 2).sum()
    b1, a1 = np.polyfit(q, dp / q, 1)                     # dP/Q = a1 + b1 Q
    spread = 100 * ((dp / q).max() / (dp / q).min() - 1); quad = 100 * b1 * Q / (a1 + b1 * Q)
    fig_dp(c, slope, a1, b1)
    x = L / (Dh * Re); dev = f_app_re(a, x) / f_re(a)
    fric = 2 * f_app_re(a, x) * mu * V * L / Dh ** 2; minor = K_MINOR * 0.5 * rho * V ** 2; hand = fric + minor

    # mesh convergence
    n2, n1, n3 = (m['mesh'][k]['min_cells_in_gap'] for k in ('V2', 'V1', 'V3'))
    r32, r21 = n1 / n2, n3 / n1
    G = gci(v2.dP, v1.dP, v3.dP, r32, r21); ext = G['extrapolated']
    h = {k: np.prod(list(m['mesh'][k]['max_size_mm'].values())) ** (1 / 3) for k in ('V1', 'V2', 'V3')}
    B = gci(v2.dP, v1.dP, v3.dP, h['V2'] / h['V1'], h['V1'] / h['V3'])      # alternative ratio: global maximum cell size
    GT = gci(v2.GPU2_Tmean, v1.GPU2_Tmean, v3.GPU2_Tmean, r32, r21)
    Tr = v1.GPU2_Tmean - T_in; gT2 = 1.25 * abs(v2.GPU2_Tmean - v1.GPU2_Tmean) / Tr / (r32 ** 2 - 1)   # order capped at 2, relative to rise
    Text = v3.GPU2_Tmean - (v1.GPU2_Tmean - v3.GPU2_Tmean) / (r21 ** 2 - 1)
    th = {k: gap_theory(n) / gap_theory(n1) for k, n in (('V2', n2), ('V3', n3))}; exact = v1.dP / gap_theory(n1)

    # 3 energy balance
    rise = P / (rho * Q / 60000 * W['cp'])

    # 4 resistance stack under the GPU; the report averages both die faces, so half the silicon counts
    S = m['stack']; A = np.prod(S['GPU2']['footprint_xz']) * 1e-6
    hc = nusselt(a) * W['k'] / Dh; mH = np.sqrt(2 * hc / (F['k'] * F['fin_width'] / 1e3)) * H; eta = np.tanh(mH) / mH
    heff = hc * (w + 2 * eta * H) / (F['pitch'] / 1e3)
    rpp = {k: S[k]['thickness'] / 1e3 / S[k]['k'] for k in ('GPU2', 'TIM', 'baseplate')}                 # m2K/W
    part = dict(die=0.5 * rpp['GPU2'] / A * v1.GPU_W, tim=rpp['TIM'] / A * v1.GPU_W, cu=rpp['baseplate'] / A * v1.GPU_W, conv=v1.GPU_W / (heff * A), fluid=rise / 2)
    tot = sum(part.values()); share = {k: 100 * v / tot for k, v in part.items()}
    tot_g = tot - rise / 2 * (1 - v1.GPU_W / P)           # coolant heated by the GPU only (it lies upstream of the HBMs)
    gmax = v1.GPU2_Tmax - T_in
    peak = m['gpu_power']['peak_W_per_mm2'] * 1e6 * (sum(rpp.values()) + 1 / heff) + rise / 2
    y1 = S['baseplate']['y'][1] / 1e3; f_up = (y1 - sensor_height()) / (S['baseplate']['thickness'] / 1e3)
    base = f_up * part['cu'] + part['conv'] + rise / 2; base_cfd = v1[SENSORS].astype(float).mean() - T_in
    ht_hand = share['conv'] + share['fluid']; ht_cfd = 100 * (Tr - part['die'] - part['tim'] - part['cu']) / Tr

    # ---------- tables ----------
    rows = [
        ('Channel Reynolds number', f'{Re:.0f} (max.\\ {Re_hi:.0f})', 'laminar model', '--', f'Far below 2300; inlet slot at most {Re_slot:.0f}'),
        (r'$\Delta p$ vs.\ flow', r'$\Delta p\propto Q$', f'$R^2={r2:.4f}$', '--', f'$\\Delta p/Q$ rises {spread:.1f}\\,\\%: small inertial term'),
        (r'$\Delta p$, medium mesh (Pa)', f'{hand:.0f}', f'{v1.dP:.0f}', tex(pc(hand, v1.dP)), 'Partly cancelling errors; see next row'),
        (r'$\Delta p$, extrapolated (Pa)', f'{hand:.0f}', f'{ext:.0f}', tex(pc(hand, ext)), 'Hand value omits manifold and impingement losses'),
        ('Coolant rise (K)', f'{rise:.1f}', f'{v1.Outlet_T - T_in:.1f} (fine: {v3.Outlet_T - T_in:.1f})', tex(pc(rise, v1.Outlet_T - T_in)), 'CFD value diluted by backflow; not a valid check'),
        (r'Baseplate mean $-T_\mathrm{in}$ (K)', f'{base:.1f}', f'{base_cfd:.1f}', tex(pc(base, base_cfd)), 'Mean of 9 sensors'),
        (r'GPU mean $-T_\mathrm{in}$ (K)', f'{tot:.1f}', f'{Tr:.1f}', tex(pc(tot, Tr)), '1-D resistance stack'),
        (r'GPU max $-T_\mathrm{in}$ (K)', f'{tot:.1f}--{peak:.1f}', f'{gmax:.1f}', 'inside range', 'Uniform power to peak flux without spreading')]
    save_table('analytical_checks', '\n'.join([
        '% generated by src/analytical_checks.py; needs \\usepackage{booktabs}', r'\begin{table*}[t]', r'\centering',
        rf'\caption{{Hand calculations against CFD at the nominal clean condition (V1: {Q}\,L/min, {P:.1f}\,W). Difference is hand relative to CFD.}}',
        r'\label{tab:analytical}', r'\footnotesize', r'\begin{tabular}{lllll}', r'\toprule',
        r'Check & Hand estimate & CFD & Difference & Comment \\', r'\midrule', *[' & '.join(r_) + r' \\' for r_ in rows], r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']))
    save_table('mesh_convergence', '\n'.join([
        '% generated by src/analytical_checks.py; needs \\usepackage{booktabs}', r'\begin{table}[t]', r'\centering',
        rf'\caption{{Mesh convergence. Refinement ratios {r32:.2f} and {r21:.2f} from the cells across each channel. The GPU row uses the formal order 2, because its '
        rf'observed order ({GT["p"]:.1f}) is not physical; its GCI is relative to the rise above the inlet.}}', r'\label{tab:gci}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule', r' & Coarse & Medium & Fine & Order & Extrap. & GCI (medium) \\', r'\midrule',
        f'Cells across channel & {n2} & {n1} & {n3} & & & \\\\',
        f'$\\Delta p$ (Pa) & {v2.dP:.0f} & {v1.dP:.0f} & {v3.dP:.0f} & {G["p"]:.2f} & {ext:.0f} & {100 * G["gci_medium"]:.0f}\\,\\% \\\\',
        f'GPU mean ($^\\circ$C) & {v2.GPU2_Tmean:.2f} & {v1.GPU2_Tmean:.2f} & {v3.GPU2_Tmean:.2f} & 2 (set) & {Text:.2f} & {100 * gT2:.1f}\\,\\% \\\\',
        r'\bottomrule', r'\end{tabular}', r'\end{table}', '']))

    md = f'''# Analytical checks

Nominal condition: run V1, {Q} L/min, {P:.1f} W, clean plate. Generated by `src/analytical_checks.py`; model values come from a private file that is not in the repository.

## Text for the Verification section

No experimental data were available, so the CFD was checked against hand calculations.
The channel Reynolds number is {Re:.0f} at the nominal flow and at most {Re_hi:.0f} over all runs, far below 2300, which supports the laminar model.
Over {len(c)} clean runs the pressure drop is nearly proportional to flow (R² = {r2:.4f}); Δp/Q rises by {spread:.1f} % from {q.min():.2f} to {q.max():.2f} L/min, consistent with an inertial loss of about {quad:.0f} % at nominal flow.
Three meshes with at least {n2}, {n1} and {n3} cells across each channel give Δp = {v2.dP:.0f}, {v1.dP:.0f} and {v3.dP:.0f} Pa: an observed order of {G['p']:.2f}, an extrapolated {ext:.0f} Pa and a grid convergence index of {100 * G['gci_medium']:.0f} % for the medium mesh, which therefore underpredicts Δp by about {100 * (1 - v1.dP / ext):.0f} %.
Laminar theory over the flow length under the gasket, with entrance and textbook minor losses, gives {hand:.0f} Pa: {pc(hand, v1.dP)} % against the medium mesh and {pc(hand, ext)} % against the extrapolated value. The second comparison is the meaningful one, and its sign is as expected because the estimate omits manifold and impingement losses.
The GPU mean temperature is far less mesh-sensitive: {v2.GPU2_Tmean:.2f}, {v1.GPU2_Tmean:.2f} and {v3.GPU2_Tmean:.2f} °C.
A one-dimensional resistance stack predicts a mean GPU rise of {tot:.1f} K above the inlet, against {Tr:.1f} K in the CFD ({pc(tot, Tr)} %). Its shares are TIM {share['tim']:.0f} %, coolant heating {share['fluid']:.0f} %, copper base {share['cu']:.0f} %, convection {share['conv']:.0f} % and silicon {share['die']:.0f} %.
He & Tang measure resistances from the coolant temperature and take convection as the remainder (about 0.8 of 1.6 °C/W, or 50 %), so their convection includes coolant heating; on the same definition ours is {ht_cfd:.0f} % ({ht_hand:.0f} % from the hand estimate alone).
The GPU maximum ({gmax:.1f} K above inlet) lies between the uniform-power stack ({tot:.1f} K) and the local peak flux without heat spreading ({peak:.1f} K); the power map heats only part of the GPU.
The energy balance gives a bulk coolant rise of {rise:.1f} K, but it is not confirmed for the full model (see below).

## Energy balance: not confirmed for the full model

The outlet is a free opening at 0 Pa gauge, and any backflow through it enters at the model's ambient temperature, {T_in:.0f} °C.
This dilutes the area-averaged `Outlet_T`, which is why its minimum is exactly {T_in:.0f} °C and its mean is only {v1.Outlet_T - T_in:.1f} K above the inlet ({v3.Outlet_T - T_in:.1f} K on the fine mesh) instead of {rise:.1f} K.
The energy balance will be checked separately on the reduced strip model, with a mass-weighted outlet temperature.

## Mesh convergence

| | Coarse (V2) | Medium (V1) | Fine (V3) | Order | Extrapolated | GCI, medium | GCI, fine |
|---|---|---|---|---|---|---|---|
| Cells across a channel | {n2} | {n1} | {n3} | | | | |
| Δp (Pa) | {v2.dP:.0f} | {v1.dP:.0f} | {v3.dP:.0f} | {G['p']:.2f} | {ext:.0f} | {100 * G['gci_medium']:.1f} % | {100 * G['gci_fine']:.1f} % |
| GPU mean (°C) | {v2.GPU2_Tmean:.2f} | {v1.GPU2_Tmean:.2f} | {v3.GPU2_Tmean:.2f} | {GT['p']:.1f} observed, 2 used | {Text:.2f} | {100 * gT2:.1f} % of rise | |

- **Refinement ratios** are {r32:.2f} and {r21:.2f}, from the minimum-cells-in-gap setting for the channels (V2 and V3 total cell counts are not available). Channel resolution controls Δp: second-order laminar theory for {n2}/{n1}/{n3} cells predicts Δp ratios to V1 of {th['V2']:.4f} and {th['V3']:.4f}; the CFD gives {v2.dP / v1.dP:.4f} and {v3.dP / v1.dP:.4f}. The same theory puts the mesh-free value at {exact:.0f} Pa, supporting the extrapolation.
- **The result depends on that choice.** Using the global maximum cell size instead (ratios {h['V2'] / h['V1']:.2f} and {h['V1'] / h['V3']:.2f}) gives order {B['p']:.2f}, {B['extrapolated']:.0f} Pa and a GCI of {100 * B['gci_medium']:.0f} %. It is rejected because that size does not set the cells inside the channels.
- **GPU mean:** an observed order of {GT['p']:.1f} is not physical for a second-order scheme, so a formal GCI is not valid; order 2 is used as a conservative cap. The trend itself is clear: {abs(v3.GPU2_Tmean - v1.GPU2_Tmean):.2f} K from medium to fine.
- **Fine mesh:** iteration convergence (V4) was only checked on the medium mesh, so V3 may be less converged at 150 iterations.
- **Effect on the dataset:** all runs use the medium mesh, so absolute Δp is biased low; blockage features are differences on that one mesh. Whether the bias is the same for blocked plates is untested until the blocked mesh runs M041c and M041f are solved.

## Remaining modelling choices

| Choice | Value | Note |
|---|---|---|
| Minor losses | K = {K_MINOR:.1f} ({minor:.0f} Pa) | Textbook: contraction 0.5, expansion 1.0, two turns 1.2 each |
| Entrance effect | {100 * (dev - 1):+.1f} % on friction | Re·Dh/L = {Re * Dh / L:.1f}: included, but small |
| Convection | Nu = {nusselt(a):.2f}, h = {hc / 1000:.1f} kW/m²K, fin efficiency {eta:.2f} | Fully developed, all walls heated |
| Coolant term | Half the total rise ({rise / 2:.1f} K) | Counting only GPU heat gives a GPU mean rise of {tot_g:.1f} K ({pc(tot_g, Tr)} %) |
| Silicon | Half the die thickness | Reported mean averages both die faces; heat enters at the far face |
| Heat path | Straight up, no spreading | Standard 1-D stack |

A linear Δp–Q curve does not prove that the real flow is laminar, because the CFD was run with a laminar model; the Reynolds number is the evidence.

**Before:** the first version assumed the water properties, TIM thickness, GPU area and flow length. It gave Δp = 3.9–5.4 kPa, a GPU mean rise of 15.2 K and a convection-plus-coolant share of 53 %.
'''
    with open(os.path.join(RESULTS, 'analytical_checks.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(md)
    print('saved results/analytical_checks.md\n')
    for r_ in rows: print(' | '.join(r_))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--extract': extract(sys.argv[2])
    else: main()
