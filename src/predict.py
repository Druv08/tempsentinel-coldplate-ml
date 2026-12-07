"""Use the saved models (models/, made by export_models.py). No training happens here."""
import json
import os
import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, 'models')


def load():
    """Saved models and metadata: dict with clean, det, zone, sev, meta."""
    M = {k: joblib.load(os.path.join(MODELS, k + '.joblib')) for k in ('clean', 'det', 'zone', 'sev')}
    with open(os.path.join(MODELS, 'meta.json')) as f:
        M['meta'] = json.load(f)
    return M


def diagnose(M, rows):
    """Diagnose runs. rows: DataFrame with flow_lpm, GPU_W, HBM7_W, HBM8_W, Sensor_1..9_T and dP.

    Returns measured, expected and residual (DataFrames; dPn is dP / flow), blocked and zone predictions, their
    probabilities, and severity (estimated for every row; meaningful only when blocked)."""
    d = rows.reset_index(drop=True).copy()
    invQ = 1 / d.flow_lpm
    d['dPn'] = d.dP / d.flow_lpm
    for p in ('GPU_W', 'HBM7_W', 'HBM8_W'):
        d[p + '_Q'] = d[p] * invQ
    basis, cols = M['meta']['basis'], M['meta']['measured']
    expected = pd.DataFrame({c: M['clean'][c].predict(d[basis]) for c in cols})
    residual = d[cols] - expected
    X = residual.values
    zp = M['zone'].predict_proba(X)
    return dict(measured=d[cols], expected=expected, residual=residual, blocked=M['det'].predict(X).astype(int),
                p_blocked=M['det'].predict_proba(X)[:, list(M['det'].classes_).index(1)], zone=M['zone'].predict(X),
                zone_proba=pd.DataFrame(zp, columns=M['zone'].classes_), severity=M['sev'].predict(X))


def check_test(M, test, saved):
    """Compare saved-model predictions on the hidden test runs with results/ml_results.json. Returns a list of mismatches."""
    from train_eval import score
    p = diagnose(M, test); bad = []
    tb = test.blocked.values == 1
    for q, z in zip(saved['test_predictions'], p['zone']):
        if q['pred_zone'] != z: bad.append(f"{q['id']}: zone {z}, saved {q['pred_zone']}")
    if [q['id'] for q in saved['test_predictions']] != list(test.id): bad.append('test IDs differ')
    if not np.allclose(p['severity'][tb], saved['test_sev']['pred'], rtol=0, atol=1e-9): bad.append('severity predictions differ')
    ref = next(r for r in saved['main'] if r['features'] == 'residual' and r['model'] == 'linear')
    for k, v in score(test, p['blocked'], p['zone'], p['severity'][tb]).items():
        if round(float(v), 3) != ref['test_' + k]: bad.append(f'{k}: {v:.4f}, saved {ref["test_" + k]}')
    return bad
