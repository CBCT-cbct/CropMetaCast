"""Fixed 10,000-cluster-bootstrap statistics; never model selection.

Registry: list of {tissue,target,scheme,label,model,path,candidate_pool_by_fold}.
`labels` is accepted as an alias for label. CSV columns are line, outer_fold,
eval_row, y_eval, pred. Paths may be absolute or relative to the registry file.
Stack candidate pools must explicitly identify G11/G12 for F12d validation.
Only a complete set of the 50 pre-specified comparisons receives results.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from g2_frozen import sha256


FAMILY_COUNTS = {'F12a': 10, 'F12b': 10, 'F12c': 18, 'F12d': 12}
KEY_FIELDS = ('tissue', 'target', 'scheme', 'label', 'model')


def arm_spec(test, side):
    name = test['arm_' + side]
    require_g11 = '(with G11)' in name
    name = name.replace('(with G11)', '').strip()
    suffix = re.search(r'\s+(L[12])$', name)
    labels = test['train_labels']
    label = labels.split(';')[0 if side == 'A' else 1].split(':')[-1] if ';' in labels else labels
    if suffix:
        assert suffix.group(1) == label
        name = name[:suffix.start()].strip()
    return (test['tissue'], test['target'], test['scheme'], label, name), require_g11


def entry_key(entry):
    label = entry.get('label', entry.get('labels', entry.get('train_labels')))
    if label not in ('L1', 'L2'):
        raise ValueError('Registry label/labels must be the string L1 or L2')
    return (entry['tissue'], entry['target'], entry['scheme'], label, entry['model'])


def candidate_pools(entry):
    by_fold = entry.get('candidate_pool_by_fold')
    if by_fold is not None:
        if isinstance(by_fold, dict):
            assert set(map(int, by_fold)) == set(range(7)), 'Candidate pools missing outer folds'
            return [by_fold[str(k)] if str(k) in by_fold else by_fold[k] for k in range(7)]
        assert len(by_fold) == 7
        return by_fold
    pool = entry.get('candidate_pool', entry.get('components'))
    assert pool is not None, 'Stack registry must record candidate pool, not just selected components'
    return [pool] * 7


def _has_family(pool, family):
    if isinstance(pool, dict):
        pool = list(pool)
    return any(re.match(r'^' + re.escape(family) + r'(?:$|[^0-9])', str(name)) for name in pool)


def validate_arm(entry, *, require_g11=False):
    if not entry['model'].startswith('Stack12'):
        return
    pools = candidate_pools(entry)
    if require_g11:
        assert all(_has_family(pool, 'G11') for pool in pools), 'with-G11 comparison lacks G11 candidate in a fold'
    amp = '+AMPset' in entry['model']
    assert all(_has_family(pool, 'G12') == amp for pool in pools), 'AMP/no-AMP candidate pools disagree with arm identity'


def validate_registry(data, registry, *, base_dir=None):
    """Read-only validation against the exact effective 7-fold L1 evaluation set."""
    if isinstance(registry, (str, Path)):
        file = Path(registry)
        base_dir = file.parent
        registry = json.loads(file.read_text(encoding='utf-8-sig'))
    if isinstance(registry, dict):
        registry = registry.get('records', registry.get('registry'))
    assert isinstance(registry, list)
    base_dir = Path(base_dir or '.')
    paths = dict(leaf=data.project/'reports/step10_20261024/label_cleaning/design/bootstrap_weights_leaf.npy',
                 kernel=data.project/'reports/step8_20261023/kernel/setup/bootstrap_weights_kernel.npy')
    weights = {t: np.load(data.rt.observe(path), mmap_mode='r') for t, path in paths.items()}
    assert weights['leaf'].shape == (10000, 390) and weights['kernel'].shape == (10000, 1327)
    expected, weight_views, result, issues = {}, {}, {}, []
    for original in registry:
        try:
            entry = dict(original)
            key = entry_key(entry)
            assert key not in result, 'Duplicate registry key'
            entry['label'] = key[3]
            assert entry.get('evaluation_label', 'L1') == 'L1', 'All evaluations must use L1'
            dataset = key[:3]
            if dataset not in expected:
                rows = []
                for k in range(7):
                    fold = data.fold(*dataset, k)
                    rows.append(pd.DataFrame(dict(line=fold['eval_ids'], eval_row=fold['eval_rows'],
                                                  outer_fold=k, y_eval=fold['y_eval'])))
                expected[dataset] = pd.concat(rows, ignore_index=True).sort_values('eval_row').reset_index(drop=True)
                weight_views[dataset] = np.asarray(weights[key[0]][:, expected[dataset].eval_row.to_numpy(int)])
            truth = expected[dataset]
            path = Path(entry['path'])
            if not path.is_absolute():
                path = base_dir/path
            frame = pd.read_csv(path, dtype={'line': str}, float_precision='round_trip')
            if 'role' in frame:
                frame = frame.loc[frame.role == 'test'].copy()
            assert set(('line', 'outer_fold', 'eval_row', 'y_eval', 'pred')).issubset(frame.columns)
            assert frame.line.is_unique and frame.eval_row.is_unique, 'Repeated evaluation sample'
            assert set(frame.outer_fold.astype(int)) == set(range(7)), 'Incomplete seven outer folds'
            assert np.array_equal(frame.outer_fold, frame.outer_fold.astype(int))
            assert np.array_equal(frame.eval_row, frame.eval_row.astype(int))
            frame = frame.sort_values('eval_row').reset_index(drop=True)
            for column in ('line', 'eval_row', 'outer_fold', 'y_eval'):
                assert np.array_equal(frame[column].to_numpy(), truth[column].to_numpy()), 'Evaluation mismatch: ' + column
            assert np.isfinite(frame[['y_eval', 'pred']].to_numpy()).all(), 'Missing/nonfinite expected prediction'
            assert len(frame) > 1 and np.var(frame.y_eval) > 0
            entry['path'] = str(path.resolve())
            entry['sha256'] = sha256(path)
            result[key] = dict(entry=entry, frame=frame, W=weight_views[dataset])
        except Exception as error:
            issues.append(dict(entry={k: original.get(k) for k in KEY_FIELDS}, error=repr(error)))
    return result, issues


def comparison_inputs(protocol, validated):
    tests = protocol['primary_tests']
    assert len(tests) == 50 and Counter(t['family'] for t in tests) == FAMILY_COUNTS
    resolved, issues = [], []
    for index, test in enumerate(tests):
        try:
            arms = []
            for side in ('A', 'B'):
                key, require = arm_spec(test, side)
                assert key in validated, 'Missing arm: ' + repr(key)
                item = validated[key]
                validate_arm(item['entry'], require_g11=require)
                arms.append(item)
            a, b = arms
            for column in ('line', 'eval_row', 'outer_fold', 'y_eval'):
                assert np.array_equal(a['frame'][column], b['frame'][column]), 'Paired arms differ: ' + column
            assert np.array_equal(a['W'], b['W']), 'Paired arms have different bootstrap weights'
            resolved.append((index, test, a, b))
        except Exception as error:
            issues.append(dict(test_index=index, **test, error=repr(error)))
    return resolved, issues


def decision(row):
    if row['p_holm'] < .05 and row['dR2'] >= .01 and row['dR2_lo'] > 0:
        return 'improvement'
    if row['dR2_hi'] < 0:
        return 'worse'
    return 'no clear change'


def score_validated(protocol, validated, frozen_stats):
    """Numerical core for already validated frames; also supports synthetic tests."""
    resolved, issues = comparison_inputs(protocol, validated)
    if issues:
        return dict(status='incomplete', completed_primary_tests=len(resolved), required_primary_tests=50,
                    issues=issues, metrics=[], contrasts=[])
    metrics = []
    for key, item in sorted(validated.items()):
        frame, W = item['frame'], item['W']
        assert len(W) == 10000
        z = frozen_stats.bootstrap(frame.y_eval.to_numpy(), frame.pred.to_numpy(), W)
        assert np.isfinite(z['R2_boot']).all(), 'Undefined bootstrap R2'
        metrics.append(dict(zip(KEY_FIELDS, key), n=z['n'], R2=float(z['R2'][0]),
                            R2_lo=float(np.percentile(z['R2_boot'][:, 0], 2.5)),
                            R2_hi=float(np.percentile(z['R2_boot'][:, 0], 97.5)),
                            r=float(z['r'][0]), r_lo=float(np.nanpercentile(z['r_boot'][:, 0], 2.5)),
                            r_hi=float(np.nanpercentile(z['r_boot'][:, 0], 97.5)),
                            inference='descriptive', evaluation_label='L1', path=item['entry'].get('path')))
    contrasts = []
    for index, test, a, b in resolved:
        f, g = a['frame'], b['frame']
        z = frozen_stats.bootstrap(f.y_eval.to_numpy(), np.column_stack([f.pred, g.pred]), a['W'])
        delta = z['R2_boot'][:, 0] - z['R2_boot'][:, 1]
        assert np.isfinite(delta).all()
        contrasts.append(dict(test_index=index, **test, n=z['n'], evaluation_label='L1',
                              R2_A=float(z['R2'][0]), R2_B=float(z['R2'][1]),
                              dR2=float(z['R2'][0] - z['R2'][1]),
                              dR2_lo=float(np.percentile(delta, 2.5)), dR2_hi=float(np.percentile(delta, 97.5)),
                              p=float((1 + np.sum(delta <= 0)) / (len(delta) + 1))))
    for family, count in FAMILY_COUNTS.items():
        group = [row for row in contrasts if row['family'] == family]
        assert len(group) == count
        adjusted = frozen_stats.adjusted_p([row['p'] for row in group], 'holm')
        for row, value in zip(group, adjusted):
            row['p_holm'] = float(value)
            row['verdict'] = decision(row)
    return dict(status='complete', completed_primary_tests=50, required_primary_tests=50,
                issues=[], metrics=metrics, contrasts=contrasts,
                note='Pooled outer OOF R2; fixed Ward-50 count weights; Holm separately within F12a/b/c/d. No selection uses outer predictions.')


def frozen_statistics(data):
    return data.rt.extract('tuning_frozen_statistics',
        data.project/'reports/step8_20261023/kernel/scripts/statistics_kernel.py', ['bootstrap', 'adjusted_p'])


def compute_statistics(data, registry, out=None, *, independent=True, base_dir=None):
    """Validate all expected predictions before scoring; optional output under OUT12."""
    validated, issues = validate_registry(data, registry, base_dir=base_dir)
    if issues:
        result = dict(status='incomplete', required_primary_tests=50, completed_primary_tests=0,
                      issues=issues, metrics=[], contrasts=[])
    else:
        result = score_validated(data.rt.protocol, validated, frozen_statistics(data))
    if result['status'] == 'complete' and independent:
        from tuning_statistics_recompute import independent_recompute
        result['independent_recomputation'] = independent_recompute(data.rt.protocol, validated, result['contrasts'])
        assert result['independent_recomputation']['passed'], 'Independent statistics recomputation failed'
    if out is not None:
        root = Path(out)
        dest = root/'stats'
        dest.mkdir(parents=True, exist_ok=True)
        if result['status'] == 'complete':
            pd.DataFrame(result['metrics']).to_csv(dest/'metrics_all.csv', index=False)
            pd.DataFrame(result['contrasts']).to_csv(dest/'contrasts.csv', index=False)
            if independent:
                write_json(root/'independent_recomputation.json', result['independent_recomputation'])
        write_json(dest/'statistics_status.json', {k:v for k,v in result.items() if k not in ('metrics','contrasts')})
        write_json(dest/'statistics_sources.json', dict(sources=data.rt.sources, frozen_inputs=data.rt.inputs,
                   predictions=[v['entry'] for v in validated.values()],
                   script_sha256={name:sha256(Path(__file__).parent/name) for name in
                                  ('tuning_statistics.py', 'tuning_statistics_recompute.py')}))
    return result


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, np.generic): return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x): return None
        if isinstance(x, Path): return str(x)
        return x
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'data', 'design', 'cache', 'registry', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    from tuning_data import step12Data
    with threadpool_limits(1):
        data = step12Data(args.project, args.data, args.design, args.cache)
        result = compute_statistics(data, args.registry, args.out)
    print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','contrasts')}, ensure_ascii=True))
    return 0 if result['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
