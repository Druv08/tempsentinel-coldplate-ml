"""TempSentinel demo: diagnose one cold-plate run with the saved models (offline, no training).

Run from the repository root: py -3.13 -m streamlit run app/demo.py"""
import ast
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import parse_reports as pr
import predict

TEST, TRAIN, OTHER = 'TEST (never seen in training)', 'TRAIN (seen during training)', 'VERIFICATION (not used for training)'
EXTRA = 'EXTRA CHECK (never seen in training)'
ROW = {'U': 'upstream', 'M': 'middle', 'D': 'downstream'}
COL = {'L': 'left', 'C': 'centre', 'R': 'right'}
pct = lambda v: '>99%' if v > 0.995 else '<1%' if v < 0.005 else f'{v:.0%}'
zone_name = lambda z: 'none' if z == 'none' else f'{z} ({ROW[z[0]]}-{COL[z[1]]})'


@st.cache_resource
def load_all():
    """Saved models, published results, run plan plus extra-check truths, report list and plate geometry."""
    with open(os.path.join(ROOT, 'results', 'ml_results.json')) as f:
        results = json.load(f)
    extra = sorted(glob.glob(os.path.join(ROOT, 'data', 'extra_reports', '*.report')))
    files = {pr.parse_text(pr.read_file(p))[0]: p for p in pr.report_files() + extra}
    plan = pr.load_plan()
    truth = pd.read_csv(os.path.join(ROOT, 'data', 'extra_checks.csv'), dtype=str)
    plan.update({r['id']: dict(r) for _, r in truth.iterrows()})   # same fields as the run plan: blocked, zone, severity
    # Geometry constants are read (not imported) because the generator needs the unpublished base model to import.
    geo = {}
    with open(os.path.join(ROOT, 'generator', 'make_ds_lib.py')) as f:
        for node in ast.parse(f.read()).body:
            if isinstance(node, ast.Assign):
                t, v = node.targets[0], node.value
                pairs = zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]
                for a, b in pairs:
                    if getattr(a, 'id', '') in ('XB', 'ZB', 'SX', 'SZ'): geo[a.id] = ast.literal_eval(b)
    M = predict.load(); M['meta']['extra_ids'] = list(truth.id)
    return M, results, plan, files, geo


def status(rid, meta):
    if rid in meta['test_ids']: return TEST
    if rid in meta['train_ids']: return TRAIN
    if rid in meta.get('extra_ids', []): return EXTRA
    return OTHER if rid.startswith('V') else 'NEW (never seen in training)'


def plate_map(geo, res, zone, true_zone):
    """Top view in mm. add_sensors() numbers sensors along x first, then z: S1-S3 upstream, S7-S9 downstream."""
    mm = lambda v: [1000 * x for x in v]
    fig = Figure(figsize=(5.2, 4.6), layout='constrained'); ax = fig.add_subplot()
    ax.add_patch(Rectangle((0, 0), 27.075, 26.075, fc='#f7f7f7', ec='black', lw=1.2))
    for r, zb in geo['ZB'].items():
        for c, xb in geo['XB'].items():
            (x0, x1), (z0, z1) = mm(xb), mm(zb); box = ((x0, z0), x1 - x0, z1 - z0)
            ax.add_patch(Rectangle(*box, fill=False, ec='#9a9a9a', lw=0.8, ls='--'))
            if r + c == zone: ax.add_patch(Rectangle(*box, fc='#fdf0d5', ec='#D55E00', lw=3.5, zorder=2, label='Predicted zone'))
            if r + c == true_zone and true_zone != zone: ax.add_patch(Rectangle(*box, fill=False, ec='#009E73', lw=2.5, ls=':', zorder=3, label='True zone (missed)'))
            ax.text(x0 + 0.4, z1 - 0.3, r + c, va='top', fontsize=10, fontweight='bold', zorder=4)
    xy = [(x, z) for z in mm(geo['SZ']) for x in mm(geo['SX'])]
    lim = max(1.0, max(abs(v) for v in res))                # at least +-1 degC, so tiny clean residuals stay pale
    sc = ax.scatter(*zip(*xy), c=res, cmap='RdBu_r', vmin=-lim, vmax=lim, s=230, ec='black', lw=0.8, zorder=5)
    for k, ((x, z), v) in enumerate(zip(xy, res), 1):
        ax.text(x + 1.3, z, f'S{k}', va='center', fontsize=9, zorder=5)
        ax.text(x, z - 1.15, f'{v:+.2f}', va='top', ha='center', fontsize=8, zorder=5)
    ax.annotate('', (-1.6, 22), (-1.6, 3), arrowprops=dict(arrowstyle='-|>', lw=2, color='#0072B2', mutation_scale=18))
    ax.text(-2.2, 12.5, 'Flow (U to D)', rotation=90, ha='right', va='center', fontsize=10)
    ax.set(xlim=(-4.2, 27.4), ylim=(-0.3, 26.4), aspect='equal', xlabel='x (mm)', ylabel='z (mm)')
    ax.spines[:].set_visible(False)
    if ax.get_legend_handles_labels()[0]: ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=9)
    fig.colorbar(sc, ax=ax, shrink=0.8, label='Residual: measured − expected (°C)')
    return fig


def get_report(files, meta, blind):
    """Input A or B -> report text (None until one is given). Blind mode numbers the runs instead of naming them."""
    mode = st.radio('Input', ['Pick a run', 'Upload an Icepak report'], horizontal=True, label_visibility='collapsed')
    if mode == 'Pick a run':
        order = {TEST: 0, EXTRA: 1, TRAIN: 2}
        ids = sorted(files, key=lambda i: (order.get(status(i, meta), 2), i))
        label = lambda i: (f'Run #{ids.index(i) + 1}' if blind else i) + f': {status(i, meta)}'
        # Streamlit resets a selectbox when its labels change, so each mode has its own widget that starts at the last pick
        key = f'run_blind_{blind}'
        if key not in st.session_state: st.session_state[key] = st.session_state.get('picked', ids[0])
        st.session_state.picked = st.selectbox('Run', ids, format_func=label, key=key)
        return pr.read_file(files[st.session_state.picked])
    up = st.file_uploader('Icepak summary report', type=['txt', 'report'])
    return up.getvalue().decode('latin-1') if up else None


def is_hidden(text, blind):
    """True while blind mode hides the answer. Changing the run or the toggle hides it again."""
    key = (hashlib.md5(text.encode()).hexdigest(), blind)
    if st.session_state.get('shown_for') != key:
        st.session_state.update(shown_for=key, revealed=False)
    return blind and not st.session_state.revealed


def read_run(text, plan):
    """Report text -> (run ID, model inputs, raw objects). Zone and severity in the title are never read."""
    rid, title, obj = pr.parse_text(text)
    out = pr.outputs(obj)
    missing = [f'Sensor_{k}' for k in range(1, 10) if f'Sensor_{k}_T' not in out]
    if missing: raise ValueError('no temperature for ' + ', '.join(missing))
    titled = pr.title_inputs(title)
    if 'gpu_scale' not in plan.get(rid, {}): return rid, dict(titled, **out), obj   # not a planned dataset run
    exact = pr.plan_inputs(plan[rid])                        # title values are rounded; training used the plan values
    if any(abs(exact[k] - titled[k]) > (0.001 if k == 'flow_lpm' else 0.1) for k in exact):
        raise ValueError(f'its powers or flow do not match the run plan for {rid}')
    return rid, dict(exact, **out), obj


def about(results):
    r = next(q for q in results['main'] if q['features'] == 'residual' and q['model'] == 'linear')
    t = results['test_predictions']; ok = sum(q['zone'] == q['pred_zone'] for q in t)
    with st.sidebar:
        st.header('About')
        st.markdown('CFD simulation (Ansys Icepak) plays the role of the real cold plate.\n\n'
                    'The model sees only what a real plate could measure: 9 temperatures, pressure drop, flow and chip power.\n\n'
                    'A clean-plate model predicts what each sensor *should* read. The **residual** (measured minus expected) is the blockage fingerprint.\n\n'
                    'Three small models read the residuals: blocked or not, which zone, how severe.')
        st.subheader(f'Hidden test ({len(t)} runs)')
        st.metric('Detection, balanced accuracy', f'{r["test_detect_bacc"]:.3f}')
        st.metric('Zone accuracy', f'{r["test_zone_acc"]:.1%}', f'{ok} of {len(t)} runs', delta_color='off', delta_arrow='off')
        st.metric('Severity, mean absolute error', f'{r["test_sev_mae"]:.3f}')


def main():
    st.set_page_config(page_title='TempSentinel', layout='wide')
    st.markdown('<style>.block-container {padding: 1.5rem 2.5rem 1rem}'
                '[data-testid="stHorizontalBlock"] {flex-wrap: wrap} [data-testid="stColumn"] {min-width: 265px} [data-testid="stTable"] :is(td, th) {padding: 5px !important} [data-testid="stTable"] :is(td, th, p) {font-size: 14px !important}</style>', unsafe_allow_html=True)   # fit one screen; stack panels when narrow
    st.header('TempSentinel: cold-plate blockage diagnosis')
    M, results, plan, files, geo = load_all(); meta = M['meta']
    about(results)
    blind = st.toggle('Blind mode', help='Hides the run ID and the true answer until you reveal them.')
    text = get_report(files, meta, blind)
    if text is None: st.info('Upload a summary report to start.'); return
    try:
        rid, run, obj = read_run(text, plan)
    except (AttributeError, KeyError, ValueError) as e:
        why = str(e) if isinstance(e, ValueError) else 'the title line or the inlet/outlet pressure is missing'
        st.error(f'This report cannot be used: {why}.'); return
    stat = status(rid, meta)
    hidden = is_hidden(text, blind); name = 'this run' if hidden else rid
    st.markdown(f'**{"Hidden run" if hidden else "Run " + rid}: {stat}**')
    if stat == TRAIN: st.warning(f'The model saw {name} during training, so this is not a fair test of accuracy.')
    outside = [k for k, (lo, hi) in meta['train_range'].items() if not 0.98 * lo <= run[k] <= 1.02 * hi]   # 2 % margin
    if outside: st.warning('Outside the range the model was trained on: ' + ', '.join(outside) + '. Treat the result with caution.')

    p = predict.diagnose(M, pd.DataFrame([run]))
    blocked, pb, zmodel = bool(p['blocked'][0]), p['p_blocked'][0], p['zone'][0]
    zp, sev = p['zone_proba'].iloc[0], p['severity'][0]
    true = plan.get(rid)

    st.subheader('Inputs')
    values = [('GPU power', f'{run["GPU_W"]:.1f} W'), ('HBM7 power', f'{run["HBM7_W"]:.1f} W'), ('HBM8 power', f'{run["HBM8_W"]:.1f} W'),
              ('Flow (L/min)', f'{run["flow_lpm"]:.3f}'), ('Inlet pressure', f'{obj["Inlet_P"]["mean"]:.0f} Pa'), ('Outlet pressure', f'{obj["Outlet_P"]["mean"]:.1f} Pa')]
    cells = ''.join(f'<div><div style="font-size:14px;opacity:0.75">{n}</div><div style="font-size:28px;white-space:nowrap">{v}</div></div>' for n, v in values)
    # wraps onto more rows in a narrow window instead of cutting numbers off
    st.markdown(f'<div class="ts-in" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:8px 16px;margin-bottom:12px">{cells}</div>', unsafe_allow_html=True)

    left, right, plate = st.columns([1, 1.05, 1.25], gap='medium')
    with left:
        st.subheader('Step 1: Physics check')
        f = run['flow_lpm']
        tab = pd.DataFrame(dict(Expected=p['expected'].iloc[0], Measured=p['measured'].iloc[0], Residual=p['residual'].iloc[0]))
        tab.loc['dPn'] *= f                                  # the model works with dP / flow; show Pa
        tab.index = [f'Sensor_{k}' for k in range(1, 10)] + ['ΔP (Pa)']
        show = tab.astype(object)
        for i in tab.index:
            n = 0 if 'Pa' in i else 2
            show.loc[i] = [f'{tab.loc[i, "Expected"]:.{n}f}', f'{tab.loc[i, "Measured"]:.{n}f}', f'{tab.loc[i, "Residual"]:+.{n}f}']
        st.table(show)
        st.caption('Temperatures in °C. Expected = clean-plate model at this power and flow. Residual = measured − expected.')
    with right:
        st.subheader('Step 2: ML diagnosis')
        colour, word = ('#B3261E', 'BLOCKED') if blocked else ('#1B6E3C', 'CLEAN')
        (z1, p1), (z2, p2) = zp.sort_values(ascending=False).head(2).items()      # z1 is always the zone model's prediction
        lines = (f'Zone: <b>{zone_name(z1)}</b> {pct(p1)}<div style="font-size:17px;opacity:0.9">2nd guess: {zone_name(z2)} {pct(p2)}</div>'
                 + (f'Severity: <b>{sev:.2f}</b> (0 to 1)' if blocked else 'Severity: not applicable'))
        st.markdown(f'<div style="background:{colour};color:white;border-radius:10px;padding:16px 24px;margin-bottom:12px"><div style="font-size:44px;font-weight:700;line-height:1.2">{word}</div>'
                    f'<div style="font-size:15px;margin-bottom:6px">Blockage probability {pct(pb)}</div><div style="font-size:21px">{lines}</div></div>', unsafe_allow_html=True)
        if blocked != (zmodel != 'none'):
            st.warning(f'The two models disagree: detection says {word.lower()}, the zone model says {zone_name(zmodel)} ({zp[zmodel]:.0%}).')
        if hidden:
            st.button('Reveal answer', type='primary', on_click=lambda: st.session_state.update(revealed=True))
        elif true:
            tb, tz, ts = true['blocked'] == '1', true['zone'], float(true['severity']); mark = lambda ok: '✓' if ok else '✗'
            rows = [('Status', word, 'BLOCKED' if tb else 'CLEAN', mark(blocked == tb)), ('Zone', zmodel, tz, mark(zmodel == tz)),
                    ('Severity', f'{sev:.2f}' if blocked else 'n/a', f'{ts:.2f}' if tb else 'n/a', mark(blocked == tb and (not tb or abs(sev - ts) <= 0.1)))]
            st.table(pd.DataFrame(rows, columns=['', 'Predicted', 'TRUE', 'Match']).set_index(''))
            st.caption('True values come from the run plan and are not given to the model. Severity counts as a match within ±0.10.')
    with plate:
        st.subheader('Plate map (top view)')
        st.pyplot(plate_map(geo, p['residual'].iloc[0][meta['sensors']].tolist(), zmodel, true['zone'] if true and not hidden else None))


main()
