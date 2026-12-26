"""Independent primary-statistics implementation, from aligned prediction rows.

Metric, bootstrap, Holm and decision arithmetic are intentionally separate from
tuning_ext_stats. Only authorization and prediction-file loading are shared.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tuning_ext_stats import require_authorization


NUMERIC_FIELDS = ('R2_A', 'R2_B', 'dR2', 'dR2_lo', 'dR2_hi', 'p', 'p_holm', 'n', 'n_pos_folds')


def independent_contrast(y, a, b, weights, folds, *, authorization=None):
    require_authorization(authorization)
    y, a, b = [np.asarray(x, dtype=float) for x in (y, a, b)]
    weights, folds = np.asarray(weights), np.asarray(folds)
    if y.ndim != 1 or a.shape != y.shape or b.shape != y.shape or folds.shape != y.shape:
        raise ValueError('Invalid prediction shapes')
    if not all(np.isfinite(x).all() for x in (y, a, b, weights)):
        raise ValueError('Nonfinite primary result')
    if weights.ndim != 2 or weights.shape[1] != len(y) or np.any(weights < 0):
        raise ValueError('Invalid bootstrap matrix')
    if set(np.unique(folds)) != set(range(7)):
        raise ValueError('Require all seven outer folds')
    denom = float(np.dot(y-y.mean(), y-y.mean()))
    if denom <= 0: raise ValueError('Constant pooled labels')
    ea, eb = (y-a)**2, (y-b)**2
    ra, rb = 1-ea.sum()/denom, 1-eb.sum()/denom
    distribution = np.empty(weights.shape[0], dtype=float)
    # Direct centered weighted sums constitute an independent implementation.
    for i, w in enumerate(weights):
        total = w.sum()
        if total <= 0: raise ValueError('Empty bootstrap replicate')
        mean = np.dot(w, y)/total
        variance_sum = np.dot(w, (y-mean)**2)
        if variance_sum <= 0: raise ValueError('Constant bootstrap labels')
        distribution[i] = (np.dot(w, eb)-np.dot(w, ea))/variance_sum
    lower, upper = np.percentile(distribution, (2.5, 97.5))
    npos = 0
    for fold in range(7):
        idx = folds == fold
        if idx.sum() < 2 or np.var(y[idx]) <= 0:
            raise ValueError('Undefined fold R2')
        npos += int(ea[idx].sum() < eb[idx].sum())
    return dict(n=len(y), R2_A=float(ra), R2_B=float(rb), dR2=float(ra-rb),
                dR2_lo=float(lower), dR2_hi=float(upper),
                p=float((sum(distribution <= 0)+1)/(len(distribution)+1)), n_pos_folds=npos)


def recompute_primary(tests, provider, *, authorization=None):
    require_authorization(authorization)
    results = []
    for item in tests:
        row = dict(item)
        row.update(independent_contrast(*provider(item), authorization=authorization))
        results.append(row)
    for family in sorted({r['family'] for r in results}):
        family_rows = [r for r in results if r['family'] == family]
        ordered = sorted(family_rows, key=lambda r: r['p'])
        running = 0.0
        for rank, row in enumerate(ordered):
            running = max(running, (len(ordered)-rank)*row['p'])
            row['p_holm'] = min(1.0, running)
            good = row['p_holm'] < .05 and row['dR2'] >= .01 and row['dR2_lo'] > 0
            bad = row['dR2_hi'] < 0
            row['verdict_tuning'] = 'improved' if good else ('worse' if bad else 'no clear change')
            row['verdict_pm002'] = 'improved' if good and row['dR2'] >= .02 else ('worse' if bad and row['dR2'] <= -.02 else 'no clear change')
    return results


def compare_recomputation(original, recomputed, *, tolerance=1e-9):
    a = {r['id']: r for r in original}
    b = {r['id']: r for r in recomputed}
    if set(a) != set(b) or len(a) != len(original) or len(b) != len(recomputed):
        raise ValueError('Independent primary ID set differs')
    diffs, decision_mismatch = [], []
    for key in a:
        for column in NUMERIC_FIELDS:
            left, right = float(a[key][column]), float(b[key][column])
            if not np.isfinite([left, right]).all():
                raise ValueError('Nonfinite independent comparison')
            diffs.append(abs(left-right))
        if any(a[key][col] != b[key][col] for col in ('verdict_tuning', 'verdict_pm002')):
            decision_mismatch.append(key)
    maximum = max(diffs, default=0.)
    return dict(status='PASS' if maximum < tolerance and not decision_mismatch else 'FAIL',
                max_abs_diff=maximum, tolerance_exclusive=tolerance, primary_count=len(a),
                verdict_mismatch_ids=decision_mismatch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--primary-csv', required=True)
    args = parser.parse_args()
    import os
    os.environ['R18_PATHS'] = args.paths
    from tuning_ext_common import atomic_json, load_paths, require_stage
    from tuning_ext_registry import load_design
    from tuning_ext_stats import authorization_from_file, load_prediction_manifest, prediction_provider
    paths = load_paths(args.paths)
    auth = authorization_from_file(args.authorization)
    if auth.kind == 'unblinded': require_stage('C8', paths)
    elif auth.kind == 'permuted': require_stage('B', paths)
    protocol = load_design(paths)
    provider = prediction_provider(*load_prediction_manifest(args.manifest, paths))
    results = recompute_primary(protocol['tests']['primary_list'], provider, authorization=auth)
    with Path(args.primary_csv).open(encoding='utf-8-sig', newline='') as f:
        original = list(csv.DictReader(f))
    report = compare_recomputation(original, results)
    root = Path(paths['OUT18']) / {'synthetic':'synthetic', 'permuted':'dryrun', 'unblinded':''}[auth.kind]
    atomic_json(root / 'independent_recomputation.json', report)
    if report['status'] != 'PASS': raise SystemExit('STOP: independent recalculation mismatch')


if __name__ == '__main__':
    main()
