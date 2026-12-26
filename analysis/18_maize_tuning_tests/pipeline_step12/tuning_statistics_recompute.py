"""Independent numerical check: centered weighted SST and explicit Holm loops.

Uses the common file/row validator, but neither the locked bootstrap nor its
Holm implementation. Recomputes every one of the 50 primary contrasts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC = ('R2_A', 'R2_B', 'dR2', 'dR2_lo', 'dR2_hi', 'p', 'p_holm')


def independent_pair(y, a, b, weights):
    y, prediction = np.asarray(y, float), np.column_stack([a, b]).astype(float)
    assert np.isfinite(y).all() and np.isfinite(prediction).all()
    residual2 = (y[:, None] - prediction)**2
    sst = sum((float(value) - float(np.mean(y)))**2 for value in y)
    point = 1 - np.sum(residual2, axis=0) / sst
    delta = np.empty(len(weights))
    for start in range(0, len(weights), 128):
        w = np.asarray(weights[start:start+128], float)
        means = np.sum(w*y[None, :], axis=1) / np.sum(w, axis=1)
        # Deliberately different from E[y²] - E[y]² in the locked code.
        denominators = np.sum(w*(y[None, :] - means[:, None])**2, axis=1)
        numerators = np.sum(w[:, :, None]*residual2[None, :, :], axis=1)
        scores = 1 - numerators/denominators[:, None]
        delta[start:start+len(w)] = scores[:, 0] - scores[:, 1]
    return dict(R2_A=float(point[0]), R2_B=float(point[1]), dR2=float(point[0]-point[1]),
                dR2_lo=float(np.quantile(delta, .025)), dR2_hi=float(np.quantile(delta, .975)),
                p=float((1 + sum(float(v) <= 0 for v in delta))/(len(delta)+1)))


def holm_explicit(values):
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    adjusted = [None]*len(values)
    previous = 0.
    for rank, original in enumerate(order):
        previous = max(previous, (len(values)-rank)*values[original])
        adjusted[original] = min(1., previous)
    return adjusted


def independent_recompute(protocol, validated, reference, tolerance=1e-9):
    from tuning_statistics import comparison_inputs, FAMILY_COUNTS
    resolved, issues = comparison_inputs(protocol, validated)
    assert not issues and len(resolved) == len(reference) == 50
    rows = []
    for index, test, a, b in resolved:
        f, g = a['frame'], b['frame']
        rows.append(dict(test_index=index, family=test['family'],
                         **independent_pair(f.y_eval.to_numpy(), f.pred.to_numpy(), g.pred.to_numpy(), a['W'])))
    for family in FAMILY_COUNTS:
        group = [row for row in rows if row['family'] == family]
        for row, value in zip(group, holm_explicit([row['p'] for row in group])):
            row['p_holm'] = value
    ref = {int(row['test_index']):row for row in reference}
    differences = []
    for row in rows:
        differences.append(dict(test_index=row['test_index'], family=row['family'],
                                **{k:abs(row[k]-float(ref[row['test_index']][k])) for k in NUMERIC}))
    maximum = max(d[k] for d in differences for k in NUMERIC)
    return dict(passed=maximum < tolerance, tests=50, tolerance=tolerance, max_abs_diff=maximum,
                methods=dict(SST='direct sum of squared deviations from weighted mean',
                             Holm='explicit ordered loop with monotone maximum'),
                differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'data', 'design', 'cache', 'registry', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    from tuning_data import step12Data
    from tuning_statistics import validate_registry, write_json
    with threadpool_limits(1):
        data = step12Data(args.project, args.data, args.design, args.cache)
        validated, issues = validate_registry(data, args.registry)
        assert not issues, issues
        reference = pd.read_csv(args.out/'stats/contrasts.csv').to_dict('records')
        result = independent_recompute(data.rt.protocol, validated, reference)
    write_json(args.out/'independent_recomputation.json', result)
    print(json.dumps(result, ensure_ascii=True))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
