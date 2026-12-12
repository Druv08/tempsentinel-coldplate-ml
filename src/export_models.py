"""Refit the final (physics-informed, linear) models exactly as in train_eval.py and save them to models/.

Exits with an error if the hidden test runs do not reproduce results/ml_results.json."""
import json
import os
import sys
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
import predict
import train_eval as te


def main():
    tr, cols = te.train, te.S + ['dPn']
    clean_runs = tr[tr.blocked == 0]
    # same fit as inside te.residual_feats, which does not return its fitted models; equality is asserted below
    clean = {c: LinearRegression().fit(clean_runs[te.BASIS], clean_runs[c]) for c in cols}
    X, b, m = te.residual_feats(tr, tr, te.S), tr.blocked.values == 1, te.models()
    M = dict(clean=clean, det=m['det'].fit(X, tr.blocked.values), zone=m['zone'].fit(X, tr.zone.values),
             sev=m['sev'].fit(X[b], tr.severity.values[b]))
    M['meta'] = dict(basis=te.BASIS, sensors=te.S, measured=cols, features=[c + '_res' for c in cols],
                     zone_classes=list(M['zone'].classes_), train_ids=list(tr.id), test_ids=list(te.test.id),
                     train_range={c: [float(tr[c].min()), float(tr[c].max())] for c in te.OP}, scikit_learn=sklearn.__version__)
    assert np.allclose(predict.diagnose(M, tr)['residual'].values, X, rtol=0, atol=1e-9), 'residuals differ from train_eval.py'

    os.makedirs(predict.MODELS, exist_ok=True)
    for k in ('clean', 'det', 'zone', 'sev'):
        joblib.dump(M[k], os.path.join(predict.MODELS, k + '.joblib'), compress=3)
    with open(os.path.join(predict.MODELS, 'meta.json'), 'w', newline='\n') as f:
        json.dump(M['meta'], f, indent=1)
    with open(os.path.join(te.ROOT, 'results', 'ml_results.json')) as f:
        bad = predict.check_test(predict.load(), te.test, json.load(f))
    if bad:
        sys.exit('MISMATCH with results/ml_results.json:\n  ' + '\n  '.join(bad))
    print(f'models/ saved; all {len(te.test)} test runs reproduce results/ml_results.json')


if __name__ == '__main__':
    main()
