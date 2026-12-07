"""Saved models must reproduce the published predictions on all 18 hidden test runs.

Run: python tests/test_demo_predictions.py"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
import parse_reports as pr
import predict
import train_eval as te


class DemoPredictions(unittest.TestCase):
    def setUp(self):
        self.M = predict.load()
        with open(os.path.join(ROOT, 'results', 'ml_results.json')) as f:
            self.saved = json.load(f)

    def test_split(self):
        self.assertEqual(self.M['meta']['test_ids'], list(te.test.id))
        self.assertEqual(self.M['meta']['train_ids'], list(te.train.id))
        self.assertEqual((len(te.train), len(te.test)), (76, 18))

    def test_table_predictions(self):
        self.assertEqual(predict.check_test(self.M, te.test, self.saved), [])

    def test_predictions_from_raw_reports(self):
        """The path the app uses: raw report -> parser -> saved models."""
        plan, rows = pr.load_plan(), {}
        for f in pr.report_files():
            rid, _, obj = pr.parse_text(pr.read_file(f))
            if rid in self.M['meta']['test_ids']:
                m = plan[rid]
                rows[rid] = dict(id=rid, zone=m['zone'], blocked=int(m['blocked']), severity=float(m['severity']), **pr.plan_inputs(m), **pr.outputs(obj))
        t = pd.DataFrame([rows[i] for i in self.M['meta']['test_ids']])
        self.assertEqual(predict.check_test(self.M, t, self.saved), [])


if __name__ == '__main__':
    unittest.main()
