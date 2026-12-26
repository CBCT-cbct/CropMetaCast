"""Protocol statistics; every operation involving evaluation labels requires authorization.

No default authorization exists. Task A uses synthetic data only. Permuted data
require an explicit permutation receipt; real labels require the task-C8 gate.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EvaluationAuthorization:
    kind: str
    evidence: dict

    def validate(self):
        if self.kind == 'synthetic' and self.evidence.get('synthetic_only') is True:
            return
        if self.kind == 'permuted' and self.evidence.get('seed') == 20261105 and self.evidence.get('permuted_within_evaluation_folds') is True:
            return
        if self.kind == 'unblinded' and self.evidence.get('task') == 'C' and self.evidence.get('step') == 8 and self.evidence.get('authorized') is True:
            gates = self.evidence.get('gates', {})
            if all(gates.get(g) == 'PASS' for g in ('G0_inputs', 'G1_c2_full', 'G5_dryrun')):
                return
        raise PermissionError('Outer evaluation is blinded: explicit valid authorization required')


def require_authorization(authorization):
    if not isinstance(authorization, EvaluationAuthorization):
        raise PermissionError('Outer evaluation is blinded')
    authorization.validate()


def authorization_from_file(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    result = EvaluationAuthorization(payload['kind'], payload['evidence'])
    result.validate()
    return result


def _arrays(y, predictions):
    y = np.asarray(y, dtype=float)
    p = np.asarray(predictions, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if y.ndim != 1 or p.ndim != 2 or p.shape[0] != len(y) or len(y) < 2:
        raise ValueError('Labels and predictions must share a nonempty evaluation row axis')
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Missing/nonfinite evaluations cannot silently change a test family')
    return y, p


def pooled_r2(y, predictions, *, authorization=None):
    require_authorization(authorization)
    y, p = _arrays(y, predictions)
    sst = np.sum((y - np.mean(y)) ** 2)
    if sst <= 0:
        raise ValueError('R2 is undefined for constant evaluation labels')
    return 1 - np.sum((y[:, None] - p) ** 2, axis=0) / sst


def weighted_r2(weights, y, predictions, *, authorization=None):
    """Same operation order as fixed cubic_core.weighted_r2 (no delegation)."""
    require_authorization(authorization)
    y, p = _arrays(y, predictions)
    w = np.asarray(weights)
    if w.ndim != 2 or w.shape[1] != len(y) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Invalid aligned bootstrap count matrix')
    wt = w.sum(1, keepdims=True)
    if np.any(wt <= 0):
        raise ValueError('Empty bootstrap evaluation replicate')
    ybar = (w @ y)[:, None] / wt
    vy = (w @ (y ** 2))[:, None] / wt - ybar ** 2
    if np.any(vy <= 0):
        raise ValueError('Bootstrap replicate has no positive label variance')
    return 1 - ((w @ ((y[:, None] - p) ** 2)) / wt) / vy


def adjust_pvalues(pvalues, method):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('p values must be finite and in [0,1]')
    if not len(p):
        return p.copy()
    order = np.argsort(p, kind='stable')
    ordered = p[order]
    if method.lower() == 'holm':
        adjusted = np.maximum.accumulate(ordered * np.arange(len(p), 0, -1))
    elif method.lower() == 'bh':
        raw = ordered * len(p) / np.arange(1, len(p) + 1)
        adjusted = np.minimum.accumulate(raw[::-1])[::-1]
    else:
        raise ValueError('Multiplicity must be Holm or BH')
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def verdicts(delta, lower, upper, adjusted_p):
    if not np.isfinite([delta, lower, upper, adjusted_p]).all() or lower > upper:
        raise ValueError('Invalid verdict inputs')
    improved = adjusted_p < 0.05 and delta >= 0.01 and lower > 0
    worse = upper < 0
    tuning = 'improved' if improved else ('worse' if worse else 'no clear change')
    unified = 'improved' if improved and delta >= 0.02 else ('worse' if worse and delta <= -0.02 else 'no clear change')
    return tuning, unified


def align_weights(weights, weight_ids, evaluation_ids):
    ids = list(map(str, weight_ids))
    evaluation = list(map(str, evaluation_ids))
    if len(ids) != len(set(ids)) or len(evaluation) != len(set(evaluation)):
        raise ValueError('Bootstrap/evaluation IDs must be unique')
    index = {name: i for i, name in enumerate(ids)}
    if any(name not in index for name in evaluation):
        raise ValueError('Evaluation ID is absent from fixed bootstrap order')
    weights = np.asarray(weights)
    if weights.shape[1] != len(ids):
        raise ValueError('Bootstrap ID axis differs from count matrix')
    return weights[:, [index[x] for x in evaluation]]


def paired_contrast(y, pred_a, pred_b, weights, outer_fold, *, authorization=None, expected_bootstraps=10000):
    require_authorization(authorization)
    y, p = _arrays(y, np.column_stack([pred_a, pred_b]))
    weights = np.asarray(weights)
    if weights.shape[0] != expected_bootstraps:
        raise ValueError('Bootstrap count differs from fixed B')
    fold = np.asarray(outer_fold)
    if fold.shape != y.shape or set(np.unique(fold)) != set(range(7)):
        raise ValueError('Exactly seven outer folds numbered 0 through 6 are required')
    r = pooled_r2(y, p, authorization=authorization)
    boot = weighted_r2(weights, y, p, authorization=authorization)
    delta = boot[:, 0] - boot[:, 1]
    lo, hi = np.quantile(delta, [0.025, 0.975])
    positives = 0
    for k in range(7):
        score = pooled_r2(y[fold == k], p[fold == k], authorization=authorization)
        positives += int(score[0] - score[1] > 0)
    return dict(n=len(y), R2_A=float(r[0]), R2_B=float(r[1]), dR2=float(r[0]-r[1]),
                dR2_lo=float(lo), dR2_hi=float(hi), p=float((1 + np.count_nonzero(delta <= 0)) / (len(delta) + 1)),
                n_pos_folds=positives)


def evaluate_tests(tests, provider, *, authorization=None, expected_families=None, method='holm', expected_bootstraps=10000):
    """provider(test) -> y, pred_A, pred_B, aligned_W, outer_fold, in that order.

    The provider must first align every prediction on the same line IDs. Missing
    arms are errors, never dropped contrasts or substituted family members.
    """
    require_authorization(authorization)
    tests = list(tests)
    if len({t['id'] for t in tests}) != len(tests):
        raise ValueError('Duplicate contrast IDs')
    if expected_families is not None:
        actual = {family: {t['id'] for t in tests if t['family'] == family} for family in {t['family'] for t in tests}}
        expected = {x['family']: set(x['test_ids']) for x in expected_families}
        if actual != expected:
            raise ValueError('Missing or altered primary family; stop instead of reducing multiplicity')
    rows = []
    for test in tests:
        row = dict(test)
        row['class'] = row.pop('cls', row.get('class', ''))
        row.update(paired_contrast(*provider(test), authorization=authorization, expected_bootstraps=expected_bootstraps))
        rows.append(row)
    for family in dict.fromkeys(r['family'] for r in rows):
        indices = [i for i, r in enumerate(rows) if r['family'] == family]
        adjusted = adjust_pvalues([rows[i]['p'] for i in indices], method)
        for i, value in zip(indices, adjusted):
            rows[i]['p_holm'] = float(value) if method.lower() == 'holm' else None
            rows[i]['q_bh'] = float(value) if method.lower() == 'bh' else None
            rows[i]['verdict_tuning'], rows[i]['verdict_pm002'] = verdicts(rows[i]['dR2'], rows[i]['dR2_lo'], rows[i]['dR2_hi'], value)
    return rows


def prediction_provider(predictions, bootstrap_by_tissue, ids_by_tissue):
    """Build a provider from (cell_id, arm[, variant]) -> prediction table.

    Each table has line, outer_fold, y_eval, y_pred arrays. Alternate label
    sensitivity tables use y_eval_L2 / y_eval_L3 without re-fitting any weights.
    """
    def provide(test):
        cell = test.get('cls', test.get('class')) + '|' + test['target'] + '|' + test['scheme']
        variant = test.get('variant', 'main')
        suffix = (variant,) if variant == 'convex' else ()
        a = predictions[(cell, test['arm_A']) + suffix]
        b = predictions[(cell, test['arm_B']) + suffix]
        ids = np.asarray(a['line']).astype(str)
        bid = np.asarray(b['line']).astype(str)
        if len(set(ids)) != len(ids) or set(ids) != set(bid) or len(bid) != len(set(bid)):
            raise ValueError('Contrasts require identical unique evaluation row sets')
        lookup = {v: i for i, v in enumerate(bid)}
        ix = np.array([lookup[v] for v in ids])
        yfield = {'S_evalL2': 'y_eval_L2', 'S_evalL3': 'y_eval_L3'}.get(variant, 'y_eval')
        y = np.asarray(a[yfield], dtype=float)
        if not np.array_equal(y, np.asarray(b[yfield], dtype=float)[ix]) or not np.array_equal(a['outer_fold'], np.asarray(b['outer_fold'])[ix]):
            raise ValueError('Evaluation labels/folds differ across arms')
        w = align_weights(bootstrap_by_tissue[test['tissue']], ids_by_tissue[test['tissue']], ids)
        return y, a['y_pred'], np.asarray(b['y_pred'])[ix], w, a['outer_fold']
    return provide


def module_contributions(primary, secondary):
    unique = {(r['class'], r['target'], r['scheme'], r['module']): r for r in primary if r['test_type'] == 'P4'}
    result = []
    for standalone in secondary:
        if standalone['test_type'] != 'S1':
            continue
        key = tuple(standalone[k] for k in ('class', 'target', 'scheme', 'module'))
        independent = unique[key]
        row = {k: standalone[k] for k in ('class', 'tissue', 'target', 'scheme', 'module')}
        row.update(standalone=standalone['dR2'], unique=independent['dR2'],
                   overlap_index=standalone['dR2'] - independent['dR2'],
                   unique_verdict_tuning=independent['verdict_tuning'], standalone_verdict_tuning=standalone['verdict_tuning'])
        result.append(row)
    return result


def load_prediction_manifest(path, paths):
    """Explicit manifest only; never glob step12 outputs or completion files."""
    import csv
    manifest = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    predictions = {}
    for item in manifest['predictions']:
        source = Path(item['path'])
        if item.get('sha256') and hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Prediction hash mismatch')
        with source.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        table = {k: np.asarray([r[k] for r in rows], dtype=str if k == 'line' else (int if k == 'outer_fold' else float)) for k in rows[0]}
        key = (item['cell'], item['arm']) + (('convex',) if item.get('variant') == 'convex' else ())
        if key in predictions:
            raise ValueError('Duplicate prediction manifest key')
        predictions[key] = table
    weights, ids = {}, {}
    for tissue, spec in manifest['bootstrap'].items():
        # Paths are registered centrally; the manifest carries only path keys.
        weights[tissue] = np.load(paths[spec['weights_path_key']], mmap_mode='r', allow_pickle=False)
        ids[tissue] = json.loads(Path(paths[spec['ids_path_key']]).read_text(encoding='utf-8-sig'))
    return predictions, weights, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--authorization', required=True)
    args = parser.parse_args()
    import os
    os.environ['R18_PATHS'] = args.paths
    authorization = authorization_from_file(args.authorization)
    from tuning_ext_registry import load_design, write_csv, secondary_tests, sensitivity_tests
    paths = json.loads(Path(args.paths).read_text(encoding='utf-8-sig'))
    from tuning_ext_common import require_stage
    if authorization.kind == 'unblinded': require_stage('C8',paths)
    elif authorization.kind == 'permuted': require_stage('B',paths)
    protocol = load_design(paths)
    predictions, weights, ids = load_prediction_manifest(args.manifest, paths)
    provider = prediction_provider(predictions, weights, ids)
    primary = evaluate_tests(protocol['tests']['primary_list'], provider, authorization=authorization,
                             expected_families=protocol['tests']['holm_families'])
    secondary = evaluate_tests(secondary_tests(protocol), provider, authorization=authorization, method='bh')
    sensitivity = []
    for variant in ('convex', 'S_evalL2', 'S_evalL3'):
        tests = [t for t in sensitivity_tests(protocol) if t['variant'] == variant]
        for secondary_flag in (False, True):
            group = [t for t in tests if t['test_type'].startswith('S') == secondary_flag]
            sensitivity.extend(evaluate_tests(group, provider, authorization=authorization, method='bh' if secondary_flag else 'holm'))
    root = Path(paths['OUT18']) / ({'synthetic': 'synthetic', 'permuted': 'dryrun', 'unblinded': ''}[authorization.kind]) / 'stats'
    write_csv(root / 'contrasts_primary.csv', primary)
    write_csv(root / 'contrasts_secondary.csv', secondary)
    write_csv(root / 'contrasts_sensitivity.csv', sensitivity)
    write_csv(root / 'module_contributions.csv', module_contributions(primary, secondary))
    metrics = []
    for key, table in predictions.items():
        cell, arm = key[:2]
        for label in ('y_eval','y_eval_L2','y_eval_L3'):
            if label in table:
                metrics.append(dict(cell=cell,arm=arm,variant=key[2] if len(key)==3 else 'main',
                                    label=label,n=len(table[label]),
                                    R2=float(pooled_r2(table[label],table['y_pred'],authorization=authorization)[0])))
    write_csv(root / 'metrics_all.csv',metrics)


if __name__ == '__main__':
    main()
