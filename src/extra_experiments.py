"""Extra experiments (physics-informed linear model unless stated):
 1. noise-augmented training vs the standard model
 2. flow extrapolation (train on one side of 0.65 L/min, test on the other)
 3. bootstrap 95 % confidence intervals of the test metrics
 4. detection rate by severity bin and zone row (CV out-of-fold)
Writes results/extra_experiments.json, results/*.csv and LaTeX tables in results/tables/.
The hidden test set is only ever scored; every choice is made by CV on the 76 training runs."""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import train_eval as te
from common import RESULTS, save_table

NOISE = [0, 0.1, 0.25, 0.5, 1.0]      # test-time noise, degC
TRAIN_SIGMAS = [0.1, 0.25, 0.5]       # candidate training noise, degC
COPIES, SEEDS, N_BOOT = 20, 20, 10000
KEYS = ['detect_bacc', 'zone_acc', 'sev_mae']


# ---------- 1. noise-augmented training ----------
def noise_curve(tr, te_df, sigma):
    """Train on tr (sigma None = standard; otherwise original + COPIES noisy copies), score te_df at each noise level.

    Sensor noise adds directly to the sensor residuals; the clean-plate model always uses noise-free clean runs and dP
    stays noise-free. The test noise draws match train_eval.py. sigma = 0 is a control: copies without any noise."""
    X, Xte = te.residual_feats(tr, tr, te.S), te.residual_feats(tr, te_df, te.S)
    ns, rep = len(te.S), np.arange(len(tr))
    if sigma is not None:
        rng = np.random.default_rng(123)
        rep = np.tile(rep, COPIES + 1)
        X = X[rep].copy()
        X[len(tr):, :ns] += rng.normal(0, 1, (len(X) - len(tr), ns)) * sigma
    y, m = tr.iloc[rep], te.models()
    b, tb = y.blocked.values == 1, te_df.blocked.values == 1
    m["sev"].set_params(n_jobs=-1)          # threads change only the last float digits, hence round(8) below
    m['det'].fit(X, y.blocked.values); m['zone'].fit(X, y.zone.values); m['sev'].fit(X[b], y.severity.values[b])
    rows = []
    for s in NOISE:
        draws = []
        for seed in range(SEEDS if s else 1):
            Z = Xte.copy()
            if s: Z[:, :ns] += np.random.default_rng(seed).normal(0, s, (ns, len(Z))).T
            draws.append(Z)
        Z, n = np.vstack(draws), len(draws)          # predict all draws at once
        pb, pz = np.split(m['det'].predict(Z), n), np.split(m['zone'].predict(Z), n)
        ps = np.split(m['sev'].predict(Z[np.tile(tb, n)]), n)
        rows.append(pd.DataFrame([te.score(te_df, *p) for p in zip(pb, pz, ps)]).mean()[KEYS])
    return pd.DataFrame(rows, index=NOISE)


def noise_experiment():
    tr, curves, score = te.train, [], {}
    for tag, sig in [('standard', None), ('copies_no_noise', 0.0)] + [(f'aug_{s}', s) for s in TRAIN_SIGMAS]:
        cv = sum(noise_curve(tr.iloc[a].reset_index(drop=True), tr.iloc[h].reset_index(drop=True), sig) for a, h in te.folds(tr)) / 5
        t = noise_curve(tr, te.test, sig)
        score[tag] = round(float((cv.detect_bacc + cv.zone_acc).mean()), 8)
        curves += [dict(model=tag, noise_C=s, **{'cv_' + k: cv.loc[s, k] for k in KEYS}, **{'test_' + k: t.loc[s, k] for k in KEYS}) for s in NOISE]
    sel = max(TRAIN_SIGMAS, key=lambda s: score[f'aug_{s}'])   # CV only
    df = pd.DataFrame(curves); df.round(4).to_csv(os.path.join(RESULTS, 'noise_augmentation.csv'), index=False)
    print('\n1. Noise augmentation (training noise chosen by CV:', sel, 'degC)\n', df.round(3).to_string(index=False))
    return dict(curves=df.round(8).to_dict('records'), selected_sigma=sel, cv_selection_score=score)


# ---------- 2. flow extrapolation ----------
def flow_extrapolation(n_rep=50):
    """Training runs only, so the hidden test set stays untouched. The clean-plate model has 7 coefficients, so the number
    of clean training runs matters; the control uses random splits with the same clean/blocked counts (no extrapolation)."""
    df, rows = te.train, []
    for name, a in [('low to high', df.flow_lpm < 0.65), ('high to low', df.flow_lpm >= 0.65)]:
        tr, ho = df[a].reset_index(drop=True), df[~a].reset_index(drop=True)
        info = dict(direction=name, n_train=len(tr), n_clean_train=int((tr.blocked == 0).sum()), n_test=len(ho), n_clean_test=int((ho.blocked == 0).sum()))
        for feat in ('raw', 'residual'):
            rows.append(dict(info, features=feat, split='extrapolation', **{k: te.evaluate(tr, ho, feat=feat)[0][k] for k in KEYS}))
            ctl = []
            for s in range(n_rep):
                rng = np.random.default_rng(s)
                idx = np.concatenate([rng.choice(df.index[df.blocked == v], int((tr.blocked == v).sum()), replace=False) for v in (0, 1)])
                A = df.loc[np.sort(idx)].reset_index(drop=True); B = df.drop(idx).reset_index(drop=True)
                ctl.append(te.evaluate(A, B, feat=feat)[0])
            rows.append(dict(info, features=feat, split='random control', **pd.DataFrame(ctl)[KEYS].mean().to_dict()))
    out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(RESULTS, 'flow_extrapolation.csv'), index=False)
    print('\n2. Flow extrapolation at 0.65 L/min\n', out.to_string(index=False))
    return out.to_dict('records')


# ---------- 3. bootstrap ----------
def bootstrap():
    """Percentile intervals from resampling the 18 test runs (clean and blocked separately); models are not retrained.
    Exact binomial intervals are added because 18 runs are few and the bootstrap cannot see errors that never occurred."""
    t = te.test; b = np.flatnonzero(t.blocked == 1); c = np.flatnonzero(t.blocked == 0)
    P = {f: te.fit_predict(te.train, t, feat=f) for f in ('raw', 'residual')}

    def stats(f, i, j):
        pb, pz, ps = P[f]; k = np.concatenate([i, j]); yb = t.blocked.values
        e = np.abs(ps - t.severity.values[b]); y = t.severity.values[b][j_pos(j)]; q = ps[j_pos(j)]
        return dict(detect_acc=(pb[k] == yb[k]).mean(), detect_bacc=((pb[i] == 0).mean() + (pb[j] == 1).mean()) / 2,
                    zone_acc=(pz[k] == t.zone.values[k]).mean(), sev_mae=e[j_pos(j)].mean(), sev_r2=1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    pos = {v: n for n, v in enumerate(b)}
    j_pos = lambda j: np.array([pos[v] for v in j])
    rng = np.random.default_rng(0); B = {f: [] for f in P}
    for _ in range(N_BOOT):
        i, j = rng.choice(c, len(c)), rng.choice(b, len(b))
        for f in P: B[f].append(stats(f, i, j))
    B = {f: pd.DataFrame(v) for f, v in B.items()}; out = []
    for f in P:
        for k, v in stats(f, c, b).items():
            r = dict(features=f, metric=k, value=v, lo=B[f][k].quantile(.025), hi=B[f][k].quantile(.975))
            if k in ('detect_acc', 'zone_acc'):
                r['exact_lo'], r['exact_hi'] = binomtest(int(round(v * len(t))), len(t)).proportion_ci(method='exact')
            out.append(r)
    for k in ('detect_bacc', 'zone_acc', 'sev_mae'):
        g = B['residual'][k] - B['raw'][k]; pt = stats('residual', c, b)[k] - stats('raw', c, b)[k]
        out.append(dict(features='residual minus raw (paired)', metric=k, value=pt, lo=g.quantile(.025), hi=g.quantile(.975)))
    out = pd.DataFrame(out).round(4); out.to_csv(os.path.join(RESULTS, 'bootstrap_ci.csv'), index=False)
    print('\n3. Test metrics with 95 % CI\n', out.to_string(index=False))
    return out.astype(object).where(out.notna(), None).to_dict('records')


# ---------- 4. detection rate ----------
def detection_rate():
    o = te.out_of_fold(te.train); bl = o[o.blocked == 1].copy()
    bl['bin'] = pd.cut(bl.severity, [0.2, 0.4, 0.6, 0.8], labels=['0.2--0.4', '0.4--0.6', '0.6--0.8'], include_lowest=True).astype(str)
    rows = []
    for row in ['U', 'M', 'D', 'All']:
        for sb in ['0.2--0.4', '0.4--0.6', '0.6--0.8', 'All']:
            g = bl[(bl.zone.str[0].eq(row) | (row == 'All')) & (bl['bin'].eq(sb) | (sb == 'All'))]
            k = int(g.pred_blocked.sum()); ci = binomtest(k, len(g)).proportion_ci(method='wilson')
            rows.append(dict(row=row, severity=sb, detected=k, n=len(g), rate=k / len(g), lo=ci.low, hi=ci.high))
    cl = o[o.blocked == 0]
    out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(RESULTS, 'detection_rate.csv'), index=False)
    fa = dict(false_alarms=int(cl.pred_blocked.sum()), n_clean=len(cl))
    print('\n4. CV detection rate\n', out.to_string(index=False), '\nfalse alarms:', fa, '\nmissed:', bl[bl.pred_blocked == 0][['id', 'zone', 'severity']].values.tolist())
    return dict(rates=out.to_dict('records'), **fa)


# ---------- tables ----------
def tables(R):
    with open(os.path.join(RESULTS, 'ml_results.json')) as f:
        main = {(r['features'], r['model']): r for r in json.load(f)['main']}
    ci = {(r['features'], r['metric']): r for r in R['bootstrap']}
    nz = {(r['model'], r['noise_C']): r for r in R['noise']['curves']}
    cells = lambda r: ' & '.join(f"{r[f'{s}_{k}']:.{3 if k == 'sev_mae' else 2}f}" for k in KEYS for s in ('cv', 'test'))
    cirow = lambda f: ' '.join(f"& & [{ci[f, k]['lo']:.{3 if k == 'sev_mae' else 2}f}, {ci[f, k]['hi']:.{3 if k == 'sev_mae' else 2}f}]" for k in KEYS)
    L = [f"{n} & {cells(main[f, m])} \\\\" + (f"\n\\quad 95\\,\\% CI {cirow(f)} \\\\" if m == 'linear' else '')
         for f, m, n in [('raw', 'linear', 'Raw, linear'), ('raw', 'rf', 'Raw, random forest'), ('raw', 'gb', 'Raw, gradient boosting'),
                         ('residual', 'linear', r'\textbf{Physics-informed, linear}'), ('residual', 'rf', 'Physics-informed, random forest'),
                         ('residual', 'gb', 'Physics-informed, gradient boosting')]]
    sel = R['noise']['selected_sigma']
    for s in (0.1, 0.25, 0.5):
        for tag, n in [('standard', 'standard'), (f'aug_{sel}', 'noise-augmented')]:
            if s == 0.1 and tag == 'standard': L.append(r'\midrule')
            L.append(f"Sensor noise {s}\\,$^\\circ$C, {n} & {cells(nz[tag, s])} \\\\")
    save_table('ml_results', '\n'.join([
        '% generated by src/extra_experiments.py; needs \\usepackage{booktabs}', r'\begin{table*}[t]', r'\centering',
        r'\caption{Blockage diagnosis results: 5-fold cross-validation on 76 training runs (CV) and 18 hidden test runs. Brackets: bootstrap 95\,\% '
        r'confidence interval of the test value. Severity always uses a random-forest regressor. Noise rows use the physics-informed linear classifiers.}',
        r'\label{tab:ml_results}', r'\footnotesize', r'\begin{tabular}{l rr rr rr}', r'\toprule',
        r' & \multicolumn{2}{c}{Detection (bal.\ acc.)} & \multicolumn{2}{c}{Zone accuracy} & \multicolumn{2}{c}{Severity MAE} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}', r'Model & CV & Test & CV & Test & CV & Test \\', r'\midrule', *L,
        r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']))
    nm = {'raw': 'Raw', 'residual': 'Physics-inf.'}
    F = [f"{r['direction'].capitalize()} & {nm[r['features']]} & {r['split'].capitalize()} & {r['detect_bacc']:.2f} & {r['zone_acc']:.2f} & {r['sev_mae']:.3f} \\\\" for r in R['flow']]
    n = {r['direction']: r for r in R['flow']}; l, h = n['low to high'], n['high to low']
    save_table('flow_extrapolation', '\n'.join([
        '% generated by src/extra_experiments.py; needs \\usepackage{booktabs}', r'\begin{table}[t]', r'\centering',
        rf"\caption{{Flow extrapolation across 0.65\,L/min (76 training runs). Low to high trains on {l['n_train']} runs ({l['n_clean_train']} clean), high to low on "
        rf"{h['n_train']} ({h['n_clean_train']} clean). Control: mean of 50 random splits with the same run counts.}}", r'\label{tab:flow}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lllrrr}', r'\toprule', r'Direction & Features & Split & Det. & Zone & MAE \\', r'\midrule', *F, r'\bottomrule', r'\end{tabular}', r'\end{table}', '']))
    q = {(r['row'], r['severity']): r for r in R['detection']['rates']}; cols = ['0.2--0.4', '0.4--0.6', '0.6--0.8', 'All']
    D = [f'{n} & ' + ' & '.join(f"{q[k, c]['detected']}/{q[k, c]['n']} ({100 * q[k, c]['rate']:.0f}\\,\\%)" for c in cols) + r' \\'
         for k, n in [('U', 'Upstream'), ('M', 'Middle'), ('D', 'Downstream'), ('All', 'All rows')]]
    save_table('detection_rate', '\n'.join([
        '% generated by src/extra_experiments.py; needs \\usepackage{booktabs}', r'\begin{table}[t]', r'\centering',
        rf"\caption{{Blocked runs detected, by severity and zone row (CV out-of-fold). False alarms: {R['detection']['false_alarms']} of {R['detection']['n_clean']} clean runs.}}",
        r'\label{tab:detection_rate}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lrrrr}', r'\toprule',
        'Zone row & ' + ' & '.join(cols) + r' \\', r'\midrule', *D, r'\bottomrule', r'\end{tabular}', r'\end{table}', '']))


def main():
    R = dict(noise=noise_experiment(), flow=flow_extrapolation(), bootstrap=bootstrap(), detection=detection_rate())
    with open(os.path.join(RESULTS, 'extra_experiments.json'), 'w', newline='\n') as f:
        json.dump(R, f, indent=1, default=float)
    tables(R)


if __name__ == '__main__':
    main()
