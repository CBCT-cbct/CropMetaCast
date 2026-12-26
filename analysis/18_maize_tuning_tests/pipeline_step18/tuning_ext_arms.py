"""Produce locked arm predictions without calculating any evaluation metric.

The public assembly API accepts explicitly aligned component arrays. Checkpoint
loading/alignment is delegated to tuning_ext_data; no step12 metrics are read here.
"""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.parse import quote

import numpy as np

from tuning_ext_registry import candidate_modules, cell_design, cell_info, components_for_modules, write_csv


SUMMARY_CONTEXT = ('cell', 'class', 'tissue', 'target', 'scheme', 'outer_fold',
                   'arm', 'method', 'variant')
SUMMARY_FIELDS = {
    'stack_weights': SUMMARY_CONTEXT + ('fit_method', 'component', 'weight', 'intercept',
                                       'n_nonzero', 'max_weight', 'large_weight'),
    'acv_selection': SUMMARY_CONTEXT + ('modules', 'components', 'steps'),
    'guard_events': SUMMARY_CONTEXT + ('context', 'component', 'n_fit', 'reason', 'all_degenerate'),
}
SELECTION_STEP_FIELDS = ('step', 'direction', 'module', 'accepted', 'components', 'modules')


def _selection_output(selection):
    """Allowlist configurations; fitting criteria must never reach a manifest."""
    return {**{key: selection[key] for key in ('cell', 'outer_fold', 'arm', 'method',
                                              'modules', 'components')},
            'steps': [{key: step[key] for key in SELECTION_STEP_FIELDS}
                      for step in selection['steps']]}


def _summary_rows(manifest, protocol, cell_id, method):
    cell = cell_info(protocol, cell_id)
    context = dict(cell=cell_id, **{'class': cell['cls']}, tissue=cell['tissue'],
                   target=cell['target'], scheme=cell['scheme'], method=method,
                   variant='convex' if method == 'convex' else 'main')
    tables = {}
    for name, fields in SUMMARY_FIELDS.items():
        rows = []
        for source in manifest[name]:
            if source.get('cell') != cell_id or source.get('method') != method:
                raise ValueError('Arm summary identity differs from its manifest')
            fold = source['outer_fold']
            if isinstance(fold, bool) or not isinstance(fold, int) or fold not in range(7):
                raise ValueError('Arm summary has an invalid outer fold')
            if name == 'acv_selection':
                source = _selection_output(source)
            row = {key: source.get(key, '') for key in fields}
            row.update(context)
            if name == 'acv_selection':
                for key in ('modules', 'components', 'steps'):
                    row[key] = json.dumps(source[key], ensure_ascii=False, separators=(',', ':'),
                                          allow_nan=False)
            rows.append(row)
        tables[name] = rows
    return tables


def export_arm_summaries(output, protocol):
    """Rebuild the three fitting-output CSVs from saved per-cell manifests.

    Fixed schemas preserve headers when no guards trigger. Rebuilding instead of
    appending makes retries idempotent and retains both stacker variants. The
    caller serializes concurrent manifest updates through write_arm_manifest.
    This function does not load predictions or compute evaluation metrics.
    """
    from tuning_ext_common import read_json, safe_path
    output = safe_path(output)
    tables = {name: [] for name in SUMMARY_FIELDS}
    n_manifests = 0
    for cell in sorted(protocol['cells'], key=lambda item: item['id']):
        for method in ('nnls', 'convex'):
            path = output / 'manifests' / (quote(cell['id'], safe='') + '__' + method + '.json')
            if not path.exists():
                continue
            current = _summary_rows(read_json(path), protocol, cell['id'], method)
            for name in tables:
                tables[name].extend(current[name])
            n_manifests += 1
    # Complete validation precedes writes. Each individual CSV is replaced
    # atomically; a rerun after interruption rebuilds all three from manifests.
    for name, fields in SUMMARY_FIELDS.items():
        path = output / 'stats' / (name + '.csv')
        temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
        write_csv(temporary, tables[name], fields=fields)
        os.replace(temporary, path)
    return dict(manifests=n_manifests, rows={name: len(rows) for name, rows in tables.items()})


def write_arm_manifest(output, protocol, cell_id, method, manifest):
    """Commit one cell and refresh summaries without concurrent append races."""
    from tuning_ext_common import atomic_json, safe_path
    if method not in ('nnls', 'convex'):
        raise ValueError('The step18 stacker is nnls or convex')
    _summary_rows(manifest, protocol, cell_id, method)
    output = safe_path(output)
    folder = output / 'manifests'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.arm_summaries.lock'
    deadline = time.monotonic() + 60.
    while True:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError('Arm summary writer lock is busy; inspect it before retrying')
            time.sleep(.05)
    try:
        os.close(descriptor)
        atomic_json(folder / (quote(cell_id, safe='') + '__' + method + '.json'), manifest)
        return export_arm_summaries(output, protocol)
    finally:
        lock.unlink()


def normalize_bundle(bundle):
    if 'components' in bundle:
        return bundle
    inner_index = np.full(len(bundle['truth']), -1, dtype=int)
    for index, (_, validation) in enumerate(bundle['folds']):
        validation = np.asarray(validation,dtype=int)
        if np.any(inner_index[validation] != -1):
            raise ValueError('Duplicate shared inner validation rows')
        inner_index[validation] = index
    if np.any(inner_index < 0):
        raise ValueError('Incomplete shared inner validation rows')
    components = {}
    for name,item in bundle['main'].items():
        if '@' in name:
            registered = name
        else:
            meta = bundle.get('metas',{}).get(name)
            if meta is not None:
                label = meta['unit']['labels']
            elif bundle.get('synthetic_only') is True:
                label = 'L1'
            else:
                raise ValueError('Unlabeled component requires unit metadata or explicit synthetic marker')
            family = {'G1_L3':'G1','G1ext_L3':'G1','T1_L3':'T1'}.get(name,name)
            registered = family+'@'+label
        if registered in components:
            raise ValueError('Duplicate canonical component identifier')
        components[registered] = dict(oof_pred=item['inner_oof'],y_pred=item['outer_pred'])
    return dict(components=components,
                oof_y_eval=bundle['truth'],inner_fold_index=inner_index,
                line=bundle['outer']['eval_ids'],y_eval=bundle['outer']['y_eval'])


def assemble_outer(rt, protocol, cell_id, outer_fold, bundle, stored_arms, *, method='nnls'):
    from tuning_ext_stack import fit_stack, meta_crossfit, select_modules
    cell = cell_info(protocol, cell_id)
    design = cell_design(protocol, cell_id)
    bundle = normalize_bundle(bundle)
    y = np.asarray(bundle['oof_y_eval'], dtype=float)
    folds = np.asarray(bundle['inner_fold_index'], dtype=int)
    line = np.asarray(bundle['line']).astype(str)
    evaluation_y = np.asarray(bundle['y_eval'], dtype=float)
    if y.shape != folds.shape or line.shape != evaluation_y.shape or len(set(line)) != len(line):
        raise ValueError('Aligned bundle has inconsistent label/fold/ID axes')
    if set(np.unique(folds)) != set(range(6)):
        raise ValueError('Six shared inner folds are required')
    meta_folds = [(np.flatnonzero(folds != k),np.flatnonzero(folds == k)) for k in range(6)]
    events, selections, fits = [], [], {}
    def matrices(names):
        if any(name not in bundle['components'] for name in names):
            raise ValueError('Missing registered component; no substitution is allowed')
        z = np.column_stack([bundle['components'][name]['oof_pred'] for name in names])
        o = np.column_stack([bundle['components'][name]['y_pred'] for name in names])
        if z.shape[0] != len(y) or o.shape[0] != len(line):
            raise ValueError('Component prediction axis is not aligned')
        return z, o
    def fit(arm, names):
        z, o = matrices(names)
        context = dict(cell=cell_id, outer_fold=int(outer_fold), arm=arm)
        previous_events = len(events)
        result = fit_stack(rt, z, o, y, method=method, component_names=names,
                           guard_events=events, context=context)
        for event in events[previous_events:]:
            event.update(context)
        fits[arm] = result
    for arm, names in design['stacked_arms'].items():
        fit(arm, names)
    candidates = candidate_modules(protocol, cell)
    for arm, direction in [('A_cv','forward'), ('A_cv_bwd','backward')]:
        def resolve(modules):
            return components_for_modules(protocol, cell, modules)
        def evaluate(names):
            z, _ = matrices(names)
            context = dict(cell=cell_id, outer_fold=int(outer_fold), arm=arm)
            previous_events = len(events)
            result = meta_crossfit(rt, z, y, meta_folds, method=method, component_names=names,
                                   guard_events=events, context=context)
            for event in events[previous_events:]:
                event.update(context)
            return result
        selection = select_modules([] if direction == 'forward' else candidates, candidates,
                                   resolve, evaluate, direction=direction)
        selections.append(dict(cell=cell_id, outer_fold=int(outer_fold), arm=arm,
                               method=method, modules=selection['modules'], components=selection['components'],
                               steps=selection['steps']))
        fit(arm, selection['components'])
    for arm in design['stored_step12_arms']:
        if arm not in stored_arms:
            raise ValueError('Missing stored comparator: ' + arm)
        pred = np.asarray(stored_arms[arm], dtype=float)
        if pred.shape != evaluation_y.shape or not np.isfinite(pred).all():
            raise ValueError('Stored comparator is not aligned')
        # Convex sensitivity does not change stored step12 comparator predictions.
        fits[arm] = dict(outer_pred=pred, method='stored', component_names=[],weights=[],intercept=None,
                         n_nonzero=None,max_weight=None,large_weight=False)
    # Raw G1 is descriptive only and does not enter the primary family.
    fits['G1_raw'] = dict(outer_pred=np.asarray(bundle['components']['G1@L1']['y_pred']), method='raw',
                          component_names=['G1@L1'], weights=[1.], intercept=0., n_nonzero=1,max_weight=1.,large_weight=False)
    predictions = {}
    for arm, result in fits.items():
        table = dict(line=line.copy(), outer_fold=np.full(len(line),int(outer_fold)),
                     y_eval=evaluation_y.copy(), y_pred=np.asarray(result['outer_pred']).copy())
        for optional in ('y_eval_L2','y_eval_L3'):
            if optional in bundle:
                table[optional] = np.asarray(bundle[optional]).copy()
        predictions[arm] = table
    return dict(predictions=predictions, fits=fits, selections=selections, guard_events=events)


def combine_outer_tables(tables):
    if len(tables) != 7:
        raise ValueError('An arm must have exactly seven outer-fold tables')
    result = {key:np.concatenate([np.asarray(t[key]) for t in tables]) for key in tables[0]}
    if len(set(result['line'])) != len(result['line']):
        raise ValueError('Repeated evaluation lines across outer folds')
    if set(np.unique(result['outer_fold'])) != set(range(7)):
        raise ValueError('Incomplete outer-fold coverage')
    return result


def export_cell(results, protocol, cell_id, output, *, method='nnls'):
    """Save predictions/configurations only; ephemeral fitting losses never enter output."""
    output = Path(output)
    cell = cell_info(protocol, cell_id)
    arms = list(results[0]['predictions'])
    if any(set(r['predictions']) != set(arms) for r in results):
        raise ValueError('Arm availability differs across outer folds')
    manifest, weights, selections, guards = [], [], [], []
    for arm in arms:
        table = combine_outer_tables([r['predictions'][arm] for r in results])
        filename = quote(arm,safe='') + '__' + cell['target_dir'] + '__' + cell['scheme'] + '.csv'
        path = output / ('preds_convex' if method == 'convex' else 'preds') / filename
        write_csv(path, [dict(zip(table,values)) for values in zip(*table.values())])
        from tuning_ext_common import sha256
        manifest.append(dict(cell=cell_id, arm=arm, variant='convex' if method=='convex' else 'main',
                             path=str(path), sha256=sha256(path)))
    for result in results:
        fold_ids = np.unique(np.concatenate([table['outer_fold'] for table in result['predictions'].values()]))
        if len(fold_ids) != 1:
            raise ValueError('One assembly result must contain one outer fold')
        fold = int(fold_ids[0])
        selections.extend(_selection_output(item) for item in result['selections'])
        for event in result['guard_events']:
            guards.append({**{key: event.get(key, '') for key in SUMMARY_FIELDS['guard_events']},
                           'cell': cell_id, 'outer_fold': fold, 'method': method})
        for arm, fit in result['fits'].items():
            for component, weight in zip(fit['component_names'],fit['weights']):
                weights.append(dict(cell=cell_id,outer_fold=fold,arm=arm,method=method,component=component,
                                    fit_method=fit['method'],
                                    weight=float(weight),intercept=fit['intercept'],n_nonzero=fit['n_nonzero'],
                                    max_weight=fit['max_weight'],large_weight=fit['large_weight']))
    return dict(predictions=manifest, stack_weights=weights, acv_selection=selections, guard_events=guards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',required=True)
    parser.add_argument('--job',required=True,help='JSON specifying cell and seven aligned bundle NPZ path keys')
    parser.add_argument('--method',choices=['nnls','convex'],default='nnls')
    args = parser.parse_args()
    import os
    os.environ['R18_PATHS'] = args.paths
    from tuning_ext_common import load_paths, read_json, runtime, require_stage
    from tuning_ext_registry import load_design
    paths = load_paths(args.paths)
    require_stage('C8',paths)
    job, protocol, rt = read_json(args.job), load_design(paths), runtime()
    results = []
    for outer, item in enumerate(job['folds']):
        with np.load(paths[item['path_key']],allow_pickle=False) as data:
            names = list(map(str,data['component_names']))
            bundle = {k:data[k].copy() for k in ('oof_y_eval','inner_fold_index','line','y_eval')}
            bundle['components'] = {name:dict(oof_pred=data['oof_pred'][:,i].copy(),y_pred=data['y_pred'][:,i].copy()) for i,name in enumerate(names)}
            for optional in ('y_eval_L2','y_eval_L3'):
                if optional in data: bundle[optional] = data[optional].copy()
            stored = {str(name):data['stored_y_pred'][:,i].copy() for i,name in enumerate(data['stored_arm_names'])}
        results.append(assemble_outer(rt,protocol,job['cell'],outer,bundle,stored,method=args.method))
    output = export_cell(results,protocol,job['cell'],paths['OUT18'],method=args.method)
    write_arm_manifest(paths['OUT18'],protocol,job['cell'],args.method,output)


if __name__ == '__main__':
    main()
