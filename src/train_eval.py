"""Train and evaluate blockage detection / localisation / severity models.
Compares raw-feature ML with physics-informed residual features, then runs
feature-set, sparse-sensor and sensor-noise studies. Writes results/ml_results.json."""
import pandas as pd, numpy as np, json, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, mean_absolute_error, r2_score, confusion_matrix
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'all_runs.csv')); d = d[d.id.str.startswith('D')].sort_values('id').reset_index(drop=True)  # fixed order -> reproducible CV folds
S = [f'Sensor_{k}_T' for k in range(1, 10)]
d['invQ'] = 1 / d.flow_lpm; d['dPn'] = d.dP / d.flow_lpm
for p in ['GPU_W', 'HBM7_W', 'HBM8_W']: d[p + '_Q'] = d[p] * d.invQ
BASIS = ['GPU_W', 'HBM7_W', 'HBM8_W', 'GPU_W_Q', 'HBM7_W_Q', 'HBM8_W_Q']
OP = ['flow_lpm', 'GPU_W', 'HBM7_W', 'HBM8_W']
train, test = d[d.test == 0].reset_index(drop=True), d[d.test == 1].reset_index(drop=True)

def residual_feats(fit_df, apply_df, sensors, use_dp=True, noise=0.0, rng=None):
    clean = fit_df[fit_df.blocked == 0]; out = pd.DataFrame(index=apply_df.index)
    cols = sensors + (['dPn'] if use_dp else [])
    for c in cols:
        lr = LinearRegression().fit(clean[BASIS], clean[c])
        x = apply_df[c].values.copy()
        if noise and c in sensors: x = x + rng.normal(0, noise, len(x))
        out[c + '_res'] = x - lr.predict(apply_df[BASIS])
    return out.values

def raw_feats(df, sensors, use_dp=True):
    return df[OP + sensors + (['dPn'] if use_dp else [])].values

def models():
    return dict(det=make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')),
                zone=make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=2.0)),
                sev=RandomForestRegressor(500, random_state=0))

def fit_predict(tr, te, feat='residual', sensors=S, use_dp=True, noise=0.0, seed=0, model_kind='linear'):
    """Train on tr, predict te. Returns (blocked, zone, severity of the truly blocked rows)."""
    rng = np.random.default_rng(seed)
    if feat == 'residual':
        Xtr = residual_feats(tr, tr, sensors, use_dp); Xte = residual_feats(tr, te, sensors, use_dp, noise, rng)
    else:
        Xtr = raw_feats(tr, sensors, use_dp); Xte = raw_feats(te, sensors, use_dp).astype(float)
        if noise: Xte[:, len(OP):len(OP)+len(sensors)] += rng.normal(0, noise, (len(te), len(sensors)))
    m = models()
    if model_kind == 'rf':
        m['det'] = RandomForestClassifier(500, random_state=0, class_weight='balanced'); m['zone'] = RandomForestClassifier(500, random_state=0)
    if model_kind == 'gb':
        m['det'] = GradientBoostingClassifier(random_state=0); m['zone'] = GradientBoostingClassifier(random_state=0)
    yb, yz = tr.blocked.values, tr.zone.values
    pb = m['det'].fit(Xtr, yb).predict(Xte); pz = m['zone'].fit(Xtr, yz).predict(Xte)
    b = tr.blocked.values == 1; tb = te.blocked.values == 1
    ps = m['sev'].fit(Xtr[b], tr.severity.values[b]).predict(Xte[tb]) if tb.any() else np.array([])
    return pb, pz, ps

def score(te, pb, pz, ps):
    """All metrics for one set of predictions."""
    tb = te.blocked.values == 1
    return dict(detect_bacc=balanced_accuracy_score(te.blocked, pb), detect_acc=accuracy_score(te.blocked, pb),
                zone_acc=accuracy_score(te.zone, pz), sev_mae=mean_absolute_error(te.severity[tb], ps) if tb.any() else np.nan,
                sev_r2=r2_score(te.severity[tb], ps) if tb.sum() > 1 else np.nan)

def evaluate(tr, te, **kw):
    pb, pz, ps = fit_predict(tr, te, **kw)
    return score(te, pb, pz, ps), pz, ps

def folds(df, k=5):
    """The fixed CV split: yields (train index, held-out index)."""
    return StratifiedKFold(k, shuffle=True, random_state=1).split(df, df.blocked)

def out_of_fold(df, **kw):
    """Pooled out-of-fold predictions: copy of df with pred_blocked, pred_zone, pred_severity (NaN if clean)."""
    o = df.copy(); o['pred_blocked'] = 0; o['pred_zone'] = ''; o['pred_severity'] = np.nan
    for tr, te in folds(df):
        h = df.iloc[te]; pb, pz, ps = fit_predict(df.iloc[tr].reset_index(drop=True), h.reset_index(drop=True), **kw)
        o.loc[h.index, 'pred_blocked'] = pb; o.loc[h.index, 'pred_zone'] = pz
        o.loc[h.index[h.blocked == 1], 'pred_severity'] = ps
    return o

def cv(df, k=5, **kw):
    res = []
    for tr, te in folds(df, k):
        r, _, _ = evaluate(df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True), **kw); res.append(r)
    return pd.DataFrame(res).mean().to_dict()

def main():
    out = {}
    print('runs: total', len(d), 'train', len(train), 'test', len(test), '| clean train', int((train.blocked == 0).sum()), 'clean test', int((test.blocked == 0).sum()))
    # 1) main comparison: raw vs residual, linear/RF/GB (CV on train + hold-out test)
    rows = []
    for feat in ['raw', 'residual']:
        for mk in ['linear', 'rf', 'gb']:
            c = cv(train, feat=feat, model_kind=mk); t, _, _ = evaluate(train, test, feat=feat, model_kind=mk)
            rows.append(dict(features=feat, model=mk, **{'cv_' + k: v for k, v in c.items()}, **{'test_' + k: v for k, v in t.items()}))
    main = pd.DataFrame(rows); out['main'] = main.round(3).to_dict('records')
    pd.set_option('display.width', 250); print(main.round(3).to_string())
    # 2) feature sets (residual, linear)
    fs = []
    for nm, sens, dp in [('sensors+dP', S, True), ('sensors only', S, False), ('dP only', [], True)]:
        c = cv(train, sensors=sens, use_dp=dp); t, _, _ = evaluate(train, test, sensors=sens, use_dp=dp)
        fs.append(dict(set=nm, **{'cv_' + k: v for k, v in c.items()}, **{'test_' + k: v for k, v in t.items()}))
    fs = pd.DataFrame(fs); out['featsets'] = fs.round(3).to_dict('records'); print(fs.round(3).to_string())
    # 3) sparse sensors: greedy backward elimination on CV zone accuracy
    cur = S[:]; path = [(len(cur), cur[:], cv(train, sensors=cur))]
    while len(cur) > 1:
        best = None
        for s_ in cur:
            trial = [x for x in cur if x != s_]; c = cv(train, sensors=trial)
            score = c['zone_acc'] + c['detect_bacc']
            if best is None or score > best[0]: best = (score, trial, c)
        cur = best[1]; path.append((len(cur), cur[:], best[2]))
    sp = []
    for n, sens, c in path:
        t, _, _ = evaluate(train, test, sensors=sens)
        sp.append(dict(n_sensors=n, sensors=','.join(x.split('_')[1] for x in sens), cv_zone=c['zone_acc'], cv_detect=c['detect_bacc'], cv_sev_mae=c['sev_mae'], test_zone=t['zone_acc'], test_detect=t['detect_bacc'], test_sev_mae=t['sev_mae']))
    sp = pd.DataFrame(sp); out['sparse'] = sp.round(3).to_dict('records'); print(sp.round(3).to_string())
    # 4) noise robustness (test set, 20 seeds)
    nz = []
    for sig in [0, 0.1, 0.25, 0.5, 1.0]:
        rs = [evaluate(train, test, noise=sig, seed=s)[0] for s in range(20 if sig else 1)]
        nz.append(dict(noise_C=sig, **pd.DataFrame(rs).mean().round(3).to_dict()))
    nz = pd.DataFrame(nz); out['noise'] = nz.to_dict('records'); print(nz.to_string())
    # 5) per-zone test results + confusion (residual linear)
    t, pz, ps = evaluate(train, test)
    cm_labels = ['none'] + sorted(set(d.zone) - {'none'})
    out['test_confusion'] = dict(labels=cm_labels, matrix=confusion_matrix(test.zone, pz, labels=cm_labels).tolist())
    out['test_predictions'] = pd.DataFrame(dict(id=test.id, zone=test.zone, pred_zone=pz, severity=test.severity)).to_dict('records')
    tb = test.blocked == 1; out['test_sev'] = dict(true=test.severity[tb].tolist(), pred=ps.tolist())
    json.dump(out, open(os.path.join(ROOT, 'results', 'ml_results.json'), 'w'), indent=1, default=float)
    print('test zone preds:', list(zip(test.id, test.zone, pz)))

if __name__ == '__main__':
    main()
