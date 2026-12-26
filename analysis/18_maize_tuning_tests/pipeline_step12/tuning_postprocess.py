"""Audited old-grid, Stack12/Auto and complete seven-fold prediction collection.

No metrics or hypothesis tests are computed here. Missing planned components
raise WaitingDependency; an incomplete pool is never silently substituted.
Main and one-SE component predictions are combined independently. The latter
repeats the same meta cross-fit and forward rule after replacing every base
component with its separately refitted one-SE version; it is descriptive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tuning_baselines import run_baseline
from tuning_combine import combine_predictions, auto_predictions
from tuning_data import step12Data, LEAF_TARGETS, KERNEL_TARGETS, L2_TARGETS
from tuning_run_unit import (WaitingDependency, fingerprint, gate_check, load_paths,
                          plain, read, sha, slug, unit_directory, verify_inputs, write_new)

G_COMPONENTS = tuple(f'G{i}' for i in range(1, 12))
T_COMPONENTS = tuple(f'T{i}' for i in range(1, 12))
AMP_TARGETS = ('Linoleic acid', 'log2(Oleic/Linoleic)')
POST_FAMILIES = dict(baseline='old_baseline', combine='Stack12')


def arguments(tissue, target, scheme, outer_fold, labels='L1', stage='full', family='Stack12'):
    return SimpleNamespace(tissue=tissue, target=target, scheme=scheme, outer_fold=int(outer_fold),
                           labels=labels, stage=stage, family=family, debug_single_candidate=False)


def _validate(args, operation):
    if args.tissue not in ('leaf', 'kernel') or args.scheme not in ('random', 'genetic'):
        raise ValueError('Invalid tissue/scheme')
    if args.target not in (LEAF_TARGETS if args.tissue == 'leaf' else KERNEL_TARGETS):
        raise ValueError('Target is outside protocol')
    if not 0 <= args.outer_fold < 7 or args.labels not in ('L1', 'L2'):
        raise ValueError('Invalid fold/label')
    if args.labels == 'L2' and (operation == 'baseline' or args.tissue != 'kernel' or args.target not in L2_TARGETS):
        raise ValueError('Baselines use L1; L2 applies only to three kernel fatty-acid targets')


def _array_equal(a, b, name):
    a, b = np.asarray(a), np.asarray(b)
    numeric = np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)
    if not np.array_equal(a, b, equal_nan=numeric):
        raise AssertionError('Alignment mismatch: ' + name)


def cpu_seconds():
    """Main process plus completed child CPU time (R/BGLR on Linux)."""
    value = time.process_time()
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        value += usage.ru_utime + usage.ru_stime
    except ImportError:
        pass
    return value


def _positions(source, requested, name, *, exact=False):
    source, requested = np.asarray(source), np.asarray(requested)
    if any(v.ndim != 1 or len(np.unique(v)) != len(v) for v in (source, requested)):
        raise AssertionError(name + ': duplicate/nonvector row indices')
    mapping = {int(r): i for i, r in enumerate(source)}
    if any(int(r) not in mapping for r in requested) or (exact and len(source) != len(requested)):
        raise AssertionError(name + ': row set differs from the shared core/evaluation set')
    return np.asarray([mapping[int(r)] for r in requested], int)


def _checkpoint_path(root, completion):
    relative = completion.get('checkpoint_relative', 'checkpoint.npz')
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise AssertionError('Checkpoint path escaped its unit directory')
    return path


def read_completed(root, *, inputs_signature=None, script_cache=None, require_budget=True):
    """Verify completion, identity, checkpoint digest and current source versions."""
    root = Path(root)
    if not (root/'completion.json').is_file():
        raise WaitingDependency('Completed unit required: ' + str(root))
    completion, identity = read(root/'completion.json'), read(root/'identity.json')
    if completion.get('status') != 'complete' or completion.get('fingerprint') != identity.get('fingerprint'):
        raise AssertionError('Completion/identity mismatch: ' + str(root))
    if completion.get('unit') != identity.get('config'):
        raise AssertionError('Completion unit differs from identity configuration')
    if fingerprint({k: v for k, v in identity.items() if k != 'fingerprint'}) != identity['fingerprint']:
        raise AssertionError('Identity fingerprint is corrupt: ' + str(root))
    if inputs_signature is not None and identity['inputs_signature'] != inputs_signature:
        raise AssertionError('Completed unit input fingerprint differs: ' + str(root))
    if require_budget and completion.get('tuning_budget_complete') is not True:
        raise WaitingDependency('Debug/incomplete tuning cannot enter postprocessing: ' + str(root))
    config = identity.get('config', {})
    if config.get('debug_single_candidate'):
        raise WaitingDependency('Debug unit cannot enter postprocessing')
    script_cache = {} if script_cache is None else script_cache
    for name, digest in identity['script_hashes'].items():
        if name not in script_cache:
            script_cache[name] = sha(Path(__file__).with_name(name))
        if script_cache[name] != digest:
            raise AssertionError('Source changed since completed dependency: ' + name)
    path = _checkpoint_path(root, completion)
    if not path.is_file() or sha(path) != completion['checkpoint_sha256']:
        raise AssertionError('Checkpoint checksum differs: ' + str(path))
    with np.load(path, allow_pickle=False) as z:
        checkpoint = {name: z[name] for name in z.files}
    if str(checkpoint['fingerprint'].item()) != identity['fingerprint']:
        raise AssertionError('Checkpoint identity differs')
    source = dict(root=str(root), completion_sha256=sha(root/'completion.json'),
                  fingerprint=identity['fingerprint'], checkpoint_sha256=completion['checkpoint_sha256'])
    return completion, checkpoint, source


def planned_components(tissue, target, labels):
    families = list(G_COMPONENTS)
    if tissue == 'leaf':
        families += list(T_COMPONENTS) + ['C1']
    if tissue == 'kernel' and labels == 'L2' and target in AMP_TARGETS:
        families += ['G12']
    return families


def require_g13_record(paths, args):
    annotation = paths.get('plantcaduceus')
    if annotation and Path(annotation).exists():
        raise WaitingDependency('PlantCaduceus table exists: coverage verification and G13 adapter required')
    root = unit_directory(paths, args, 'G13')
    file = root/'not_evaluated.json'
    if not file.is_file():
        record = dict(status='not_evaluated', family='G13', no_predictions_generated=True,
                      reason='PlantCaduceus annotation table is absent from configured paths; coverage cannot be verified',
                      configured_path=None if not annotation else str(annotation),
                      configured_file_exists=False)
        try:
            write_new(file, record)
        except FileExistsError:
            # Concurrent combination/collection processes may register the same
            # known absence. Read and validate the winner; never overwrite it.
            pass
    value = read(file)
    if value.get('status') != 'not_evaluated' or value.get('family') != 'G13' or value.get('no_predictions_generated') is not True:
        raise AssertionError('Invalid G13 unevaluated record')
    return dict(path=str(file), sha256=sha(file), record=value)


def _check_context(completion, args, family):
    config = completion['unit']
    for key in ('tissue', 'target', 'scheme', 'outer_fold', 'labels', 'stage'):
        if config.get(key) != getattr(args, key):
            raise AssertionError('Completed unit context mismatch: '+key)
    if config.get('family') != family:
        raise AssertionError('Completed unit family mismatch')


def shared_fold(data, args):
    """Core-only rows and concatenated inner evaluation labels, shared by arms."""
    outer = data.fold(args.tissue, args.target, args.scheme, args.outer_fold, args.labels)
    rows = outer['core_train_rows']
    _array_equal(rows, outer['train_rows'], 'core-only outer train')
    truth, seen = np.full(len(rows), np.nan), np.zeros(len(rows), int)
    folds = []
    for k in range(6):
        f = data.fold(args.tissue, args.target, args.scheme, args.outer_fold, args.labels, k)
        tr = _positions(rows, f['train_rows'], 'inner core train')
        va = _positions(rows, f['eval_rows'], 'inner core validation')
        if np.intersect1d(tr, va).size or len(tr) + len(va) != len(rows):
            raise AssertionError('Shared meta folds must partition core rows')
        truth[va] = f['y_eval']
        seen[va] += 1
        folds.append((tr, va))
    if not np.all(seen == 1) or not np.isfinite(truth).all():
        raise AssertionError('Incomplete core inner-label coverage')
    return outer, truth, folds


def project_component(checkpoint, target, outer, inner_truth, *, one_se=False, multitask=False):
    """Align by explicit row IDs; T11 is projected to one target, never flattened."""
    prefix = 'one_se_' if one_se else ''
    targets = [str(t) for t in checkpoint['targets']]
    if target not in targets or len(set(targets)) != len(targets):
        raise AssertionError('Checkpoint target identity mismatch')
    j = targets.index(target)
    cp = _positions(checkpoint['core_train_rows'], outer['core_train_rows'], 'component core', exact=not multitask)
    ep = _positions(checkpoint['eval_rows'], outer['eval_rows'], 'component evaluation', exact=not multitask)

    def pick(name, positions):
        value = np.asarray(checkpoint[name], float)
        if value.ndim == 2 and value.shape[1] == len(targets):
            return value[positions, j]
        if value.ndim == 1 and len(targets) == 1:
            return value[positions]
        raise AssertionError('Checkpoint array shape disagrees with target list: ' + name)

    truth = pick(prefix+'oof_y_eval', cp)
    _array_equal(truth, inner_truth, 'component inner L1 evaluation labels')
    _array_equal(pick('y_eval', ep), outer['y_eval'], 'component outer L1 evaluation labels')
    _array_equal(checkpoint['eval_ids'][ep].astype(str), outer['eval_ids'].astype(str), 'component eval IDs')
    value = dict(inner_oof=pick(prefix+'oof', cp), outer_pred=pick(prefix+'pred', ep),
                 core_ids=np.asarray(outer['train_ids'], str), outer_ids=np.asarray(outer['eval_ids'], str))
    if not np.isfinite(value['inner_oof']).all() or not np.isfinite(value['outer_pred']).all():
        raise AssertionError('Nonfinite component predictions')
    return value


def component_inner_loss(data, args, family, value, inner_truth, core_rows):
    """Target-specific replay loss; T11 selection stays joint, Auto scoring is per target."""
    losses = []
    for k in range(6):
        fold = data.fold(args.tissue, args.target, args.scheme, args.outer_fold, args.labels, k,
                         genotype_extended=args.tissue == 'leaf' and family.startswith('G'))
        va = _positions(core_rows, fold['eval_rows'], 'component scoring rows')
        scale = float(np.nanstd(fold['y_train']))
        if not scale > 0:
            raise ValueError('Component training-label SD is zero')
        losses.append(float(np.mean(((value['inner_oof'][va]-inner_truth[va])/scale)**2)))
    return dict(mean_inner_loss=float(np.mean(losses)), inner_loss_per_fold=losses)


def load_components(data, paths, args, inputs_signature, *, script_cache=None):
    outer, truth, folds = shared_fold(data, args)
    main, one, losses, one_losses, dependencies = {}, {}, {}, {}, []
    missing = []
    for family in planned_components(args.tissue, args.target, args.labels):
        source_args = arguments(args.tissue, '__multitask_leaf__' if family == 'T11' else args.target,
                                args.scheme, args.outer_fold, args.labels, args.stage, family)
        root = unit_directory(paths, source_args)
        try:
            completion, checkpoint, source = read_completed(root, inputs_signature=inputs_signature,
                                                            script_cache=script_cache)
        except WaitingDependency as error:
            missing.append(str(error))
            continue
        _check_context(completion, source_args, family)
        dependencies.append(dict(family=family, **source))
        for sensitive, store, score_store in ((False, main, losses), (True, one, one_losses)):
            value = project_component(checkpoint, args.target, outer, truth,
                                      one_se=sensitive, multitask=family == 'T11')
            value['family'] = family
            store[family] = value
            score_store[family] = component_inner_loss(data, args, family, value, truth, outer['core_train_rows'])
    if missing:
        raise WaitingDependency('All planned components are required; missing ' + str(len(missing)) + ': ' + ' | '.join(missing))
    g13 = require_g13_record(paths, args)
    return dict(outer=outer, truth=truth, folds=folds, main=main, one=one, losses=losses,
                one_losses=one_losses, dependencies=dependencies, g13=g13)


def _model_arrays(model):
    return {k: v for k, v in model.items() if k not in ('outer_pred', 'pred', 'inner_oof',
                                                      'pred_by_method', 'inner_oof_by_method')}


def combine_loaded(rt, loaded, tissue, target, labels):
    """Pure combination adapter, used by synthetic checkpoint tests too."""
    results = {}
    for suffix, components, losses in (('', loaded['main'], loaded['losses']),
                                       ('__oneSE', loaded['one'], loaded['one_losses'])):
        pools = [('Stack12_GT', list(T_COMPONENTS)+list(G_COMPONENTS)+['C1'], False)] if tissue == 'leaf' else []
        g_name = 'Stack12_G_leaf' if tissue == 'leaf' else 'Stack12_G_kernel'
        pools.append((g_name, list(G_COMPONENTS), False))
        if tissue == 'kernel' and labels == 'L2' and target in AMP_TARGETS:
            pools.append((g_name+'+AMPset', list(G_COMPONENTS)+['G12'], True))
        for name, required, amp in pools:
            absent = set(required)-set(components)
            if absent:
                raise WaitingDependency('Incomplete planned combination pool: ' + ','.join(sorted(absent)))
            pool = {family: components[family] for family in required}
            result = combine_predictions(rt, pool, loaded['truth'], loaded['folds'], include_amp=amp,
                core_ids=loaded['outer']['train_ids'], outer_ids=loaded['outer']['eval_ids'])
            result['metadata']['sensitivity'] = ('component one-SE refits, same cross-fitted meta selection' if suffix else 'primary component selections')
            results[name+suffix] = result
            if not amp:
                auto_name = 'AutoGT' if name == 'Stack12_GT' else ('AutoG_leaf' if tissue == 'leaf' else 'AutoG_kernel')
                auto = auto_predictions(pool, {key: losses[key] for key in required})
                auto['metadata']['sensitivity'] = result['metadata']['sensitivity']
                results[auto_name+suffix] = auto
    return results


def _source_hashes(operation):
    names = ['tuning_postprocess.py', 'tuning_data.py', 'g2_frozen.py', 'tuning_run_unit.py']
    names += ['tuning_baselines.py'] if operation == 'baseline' else ['tuning_combine.py']
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def _post_identity(paths, args, operation, inputs, dependencies, gates):
    config = {k: getattr(args, k) for k in ('tissue', 'target', 'scheme', 'outer_fold', 'labels', 'stage')}
    config.update(family=POST_FAMILIES[operation], operation=operation, debug_single_candidate=False)
    value = dict(config=config, inputs_signature=inputs['signature'], script_hashes=_source_hashes(operation),
                 dependencies=dependencies, gates=gates)
    value['fingerprint'] = fingerprint(value)
    return value


def _save_post(root, identity, models, outer, inner_truth, attempt, started, *, audit, cpu_started):
    arrays = dict(fingerprint=np.asarray(identity['fingerprint']), eval_rows=outer['eval_rows'],
                  eval_ids=np.asarray(outer['eval_ids'], dtype=str), y_eval=outer['y_eval'], core_train_rows=outer['core_train_rows'],
                  core_ids=np.asarray(outer['train_ids'], dtype=str), oof_y_eval=inner_truth)
    model_meta = {}
    for index, (name, result) in enumerate(models.items()):
        prefix = f'model{index:03d}'
        pred = np.asarray(result.get('outer_pred', result.get('pred')), float)
        oof = np.asarray(result['inner_oof'], float)
        if pred.shape != outer['y_eval'].shape or oof.shape != inner_truth.shape:
            raise AssertionError('Postprocess prediction shape mismatch: ' + name)
        if not np.isfinite(pred).all() or not np.isfinite(oof).all():
            raise AssertionError('Postprocess nonfinite prediction: ' + name)
        arrays[prefix+'_pred'], arrays[prefix+'_oof'] = pred, oof
        details_file = attempt/(slug(name)+'_selection.json')
        details = _model_arrays(result)
        write_new(details_file, details)
        model_meta[name] = dict(prefix=prefix, candidate_pool=result.get('candidate_pool',
            result.get('selections', {}).get('components', [])),
            selected_components=result.get('selected_components', [result['selected_component']] if 'selected_component' in result else []),
            selection_relative=str(details_file.relative_to(root)).replace('\\', '/'), selection_sha256=sha(details_file))
    checkpoint = attempt/'checkpoint.npz'
    with checkpoint.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    if _source_hashes(identity['config']['operation']) != identity['script_hashes']:
        raise RuntimeError('Postprocess source changed during execution')
    completion = dict(status='complete', fingerprint=identity['fingerprint'], unit=identity['config'],
        inputs_signature=identity['inputs_signature'], script_hashes=identity['script_hashes'],
        checkpoint_relative=str(checkpoint.relative_to(root)).replace('\\', '/'), checkpoint=str(checkpoint),
        checkpoint_sha256=sha(checkpoint), models=model_meta, tuning_budget_complete=True,
        counts_as_full_pilot=identity['config']['stage'] == 'pilot',
        seconds_total=time.perf_counter()-started, cpu_seconds_total=cpu_seconds()-cpu_started,
        cpu_time_definition='process_time plus Linux resource.RUSAGE_CHILDREN user+system difference',
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        audit=audit, outer_test_labels_used_for_selection=False)
    write_new(root/'completion.json', completion)
    return completion


def run_operation(paths, args, operation, *, data=None, inputs=None):
    started, cpu_started = time.perf_counter(), cpu_seconds()
    _validate(args, operation)
    gates = gate_check(paths, args.stage)
    inputs = verify_inputs(paths) if inputs is None else inputs
    data = step12Data(paths['project'], paths['data'], paths['design'], paths['cache']) if data is None else data
    loaded = None
    if operation == 'combine':
        loaded = load_components(data, paths, args, inputs['signature'])
        dependencies = dict(components=loaded['dependencies'], G13=loaded['g13'])
    else:
        dependencies = {}
    identity = _post_identity(paths, args, operation, inputs, dependencies, gates)
    root = unit_directory(paths, args, POST_FAMILIES[operation])
    root.mkdir(parents=True, exist_ok=True)
    if (root/'identity.json').exists():
        if read(root/'identity.json')['fingerprint'] != identity['fingerprint']:
            raise RuntimeError('Existing postprocess identity differs; use a new output root')
    else:
        write_new(root/'identity.json', identity)
    if (root/'completion.json').is_file():
        completion, _, _ = read_completed(root, inputs_signature=inputs['signature'])
        return dict(status='reused', completion=str(root/'completion.json'), fingerprint=completion['fingerprint'])
    lock = root/'.active.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), fingerprint=identity['fingerprint'])).encode())
    os.close(fd)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+f'_{os.getpid()}'
    attempt = root/'attempts'/stamp
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        if operation == 'baseline':
            result = run_baseline(data, args.tissue, args.target, args.scheme, args.outer_fold)
            outer, truth, _ = shared_fold(data, args)
            for name in ('eval_rows', 'eval_ids', 'y_eval', 'core_train_rows'):
                _array_equal(result[name], outer[name], 'baseline '+name)
            models = result['models']
            audit = dict(result['audit'], inner_label_storage='oof_y_eval is shared inner truth for alignment only; fixed baseline meta fitting retains original outer L1 rule')
        else:
            outer, truth = loaded['outer'], loaded['truth']
            models = combine_loaded(data.rt, loaded, args.tissue, args.target, args.labels)
            audit = dict(component_dependencies=loaded['dependencies'], G13=loaded['g13'],
                         missing_planned_components=False, meta_labels='oof_y_eval',
                         one_SE_definition='replace each component by independent one-SE refit, then repeat the same meta cross-fit/forward selection')
        write_new(attempt/'data_audit.json', data.manifest())
        return _save_post(root, identity, models, outer, truth, attempt, started, audit=audit, cpu_started=cpu_started)
    except Exception as error:
        write_new(attempt/'failure.json', dict(error=type(error).__name__, message=str(error),
                  fingerprint=identity['fingerprint'], no_complete_checkpoint=True))
        raise
    finally:
        if lock.is_file() and read(lock).get('pid') == os.getpid():
            lock.unlink()


def _post_model(completion, checkpoint, name):
    if name not in completion['models']:
        raise AssertionError('Completed postprocess unit lacks planned model: '+name)
    meta = completion['models'][name]
    return checkpoint[meta['prefix']+'_pred'], meta


def dataset_specs():
    for tissue, targets in (('leaf', LEAF_TARGETS), ('kernel', KERNEL_TARGETS)):
        for target in targets:
            for scheme in ('random', 'genetic'):
                yield tissue, target, scheme, 'L1'
                if tissue == 'kernel' and target in L2_TARGETS:
                    yield tissue, target, scheme, 'L2'


def expected_models(tissue, target, labels):
    families = list(G_COMPONENTS)+['G1_grid']
    if tissue == 'leaf':
        families += list(T_COMPONENTS)+['C1']
    if tissue == 'kernel' and target in AMP_TARGETS:
        families += ['G12']
    names = families + [f+'__oneSE' for f in families]
    combine = ['Stack12_G_leaf', 'AutoG_leaf'] if tissue == 'leaf' else ['Stack12_G_kernel', 'AutoG_kernel']
    if tissue == 'leaf':
        combine += ['Stack12_GT', 'AutoGT']
    if tissue == 'kernel' and labels == 'L2' and target in AMP_TARGETS:
        combine += ['Stack12_G_kernel+AMPset']
    names += combine+[f+'__oneSE' for f in combine]
    if labels == 'L1':
        names += (['Reduced_T_Gext_oldgrid', 'Reduced_Gext_only_oldgrid'] if tissue == 'leaf' else
                  ['G_stack_oldgrid']+(['G_stack_FE_oldgrid'] if target == 'log2(Oleic/Linoleic)' else []))
    return families, names


def collect_dataset(data, paths, tissue, target, scheme, labels, stage, inputs_signature, *, script_cache=None):
    """Load all seven folds before exposing any merged dataframe."""
    families, expected = expected_models(tissue, target, labels)
    tables, pools, sources = {name: [] for name in expected}, {name: {} for name in expected}, []
    g13 = []
    for fold in range(7):
        args = arguments(tissue, target, scheme, fold, labels, stage)
        outer, truth, _ = shared_fold(data, args)
        for family in families:
            a = arguments(tissue, '__multitask_leaf__' if family == 'T11' else target, scheme, fold, labels, stage, family)
            completion, cp, source = read_completed(unit_directory(paths, a), inputs_signature=inputs_signature, script_cache=script_cache)
            _check_context(completion, a, family)
            sources.append(source)
            for sensitive in (False, True):
                value = project_component(cp, target, outer, truth, one_se=sensitive, multitask=family == 'T11')
                name = family+('__oneSE' if sensitive else '')
                tables[name].append(_frame(outer, fold, value['outer_pred']))
                pools[name][str(fold)] = [family]
        for operation in ('combine',)+ (('baseline',) if labels == 'L1' else ()):
            completion, cp, source = read_completed(unit_directory(paths, args, POST_FAMILIES[operation]),
                inputs_signature=inputs_signature, script_cache=script_cache)
            _check_context(completion, args, POST_FAMILIES[operation])
            sources.append(source)
            for key in ('eval_rows', 'eval_ids', 'y_eval', 'core_train_rows'):
                _array_equal(cp[key], outer[key], 'collected postprocess '+key)
            _array_equal(cp['oof_y_eval'], truth, 'collected postprocess inner truth')
            for name in completion['models']:
                if name not in tables:
                    raise AssertionError('Unexpected model in postprocess checkpoint: '+name)
                pred, meta = _post_model(completion, cp, name)
                selection = meta.get('selection_relative')
                if selection is not None:
                    root = unit_directory(paths, args, POST_FAMILIES[operation])
                    details = (root/selection).resolve()
                    if not details.is_relative_to(root.resolve()) or sha(details) != meta['selection_sha256']:
                        raise AssertionError('Postprocess model selection audit was changed')
                tables[name].append(_frame(outer, fold, pred))
                pools[name][str(fold)] = meta['candidate_pool']
        g13.append(require_g13_record(paths, args))
    frames = {}
    for name, chunks in tables.items():
        if len(chunks) != 7 or set(pools[name]) != set(map(str, range(7))):
            raise WaitingDependency('Seven complete outer folds required for '+name)
        frame = pd.concat(chunks, ignore_index=True).sort_values('eval_row').reset_index(drop=True)
        if not frame.line.is_unique or not frame.eval_row.is_unique or set(frame.outer_fold) != set(range(7)):
            raise AssertionError('Merged prediction rows are repeated or incomplete')
        frames[name] = frame
    return dict(frames=frames, candidate_pools=pools, sources=sources, g13=g13)


def _frame(outer, fold, prediction):
    prediction = np.asarray(prediction, float)
    if prediction.shape != outer['y_eval'].shape or not np.isfinite(prediction).all():
        raise AssertionError('Invalid prediction vector for collection')
    return pd.DataFrame(dict(line=np.asarray(outer['eval_ids'], str), outer_fold=int(fold),
        eval_row=outer['eval_rows'], y_eval=outer['y_eval'], pred=prediction, y_pred=prediction))


def collect_all(paths, stage, *, data=None, inputs=None):
    """Global registry is created only after every planned dataset/model is complete."""
    gate_check(paths, stage)
    inputs = verify_inputs(paths) if inputs is None else inputs
    data = step12Data(paths['project'], paths['data'], paths['design'], paths['cache']) if data is None else data
    datasets, dependencies, g13, missing, scripts = [], [], [], [], {}
    for tissue, target, scheme, labels in dataset_specs():
        try:
            result = collect_dataset(data, paths, tissue, target, scheme, labels, stage, inputs['signature'], script_cache=scripts)
        except WaitingDependency as error:
            missing.append(dict(tissue=tissue, target=target, scheme=scheme, labels=labels, reason=str(error)))
            continue
        datasets.append((tissue, target, scheme, labels, result))
        dependencies.extend(result['sources'])
        g13.extend(result['g13'])
    if missing:
        raise WaitingDependency('Global registry withheld: '+json.dumps(missing, ensure_ascii=False))
    destination = paths['out']/'collected'/stage
    identity = dict(inputs_signature=inputs['signature'], dependencies=dependencies,
                    script_sha256=sha(Path(__file__)), stage=stage, G13=g13)
    identity['fingerprint'] = fingerprint(identity)
    if (destination/'completion.json').is_file():
        prior = read(destination/'completion.json')
        if prior['fingerprint'] != identity['fingerprint']:
            raise RuntimeError('Collected registry fingerprint differs; do not overwrite')
        for relative, digest in prior['files'].items():
            if sha(destination/relative) != digest:
                raise AssertionError('Collected artifact checksum changed')
        return dict(status='reused', registry=str(destination/'registry.json'), fingerprint=identity['fingerprint'])
    # An interrupted collection remains auditable; a retry gets its own attempt
    # directory. Only registry/completion are published at the stable location.
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination/'.active.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid())).encode())
    os.close(fd)
    attempt = destination/'attempts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        write_new(attempt/'identity.json', identity)
        records, files = [], {}
        for tissue, target, scheme, labels, result in datasets:
            for name, frame in result['frames'].items():
                path = attempt/tissue/slug(target)/(slug(name)+'__'+scheme+'__'+labels+'.csv')
                path.parent.mkdir(parents=True, exist_ok=True)
                # 17 significant digits plus round-trip readers preserve exact
                # y_eval bytes demanded by paired downstream statistics.
                with path.open('x', encoding='utf-8', newline='') as handle:
                    frame.to_csv(handle, index=False, float_format='%.17g')
                check = pd.read_csv(path, dtype={'line': str}, float_precision='round_trip')
                _array_equal(check['y_eval'], frame['y_eval'], 'CSV exact label round trip')
                _array_equal(check['pred'], frame['pred'], 'CSV exact prediction round trip')
                relative = str(path.relative_to(destination)).replace('\\', '/')
                files[relative] = sha(path)
                records.append(dict(tissue=tissue, target=target, scheme=scheme, label=labels, model=name,
                    path=relative, sha256=files[relative], evaluation_label='L1',
                    candidate_pool_by_fold=result['candidate_pools'][name], sensitivity=name.endswith('__oneSE')))
        registry = dict(schema='step12_prediction_registry_v1', status='complete', fingerprint=identity['fingerprint'],
                        records=records, unevaluated=G13_records(g13), statistics_computed=False)
        write_new(destination/'registry.json', registry)
        files['registry.json'] = sha(destination/'registry.json')
        completion = dict(status='complete', fingerprint=identity['fingerprint'], registry=str(destination/'registry.json'),
                          model_dataset_count=len(records), files=files, statistics_computed=False)
        write_new(destination/'completion.json', completion)
        return completion
    finally:
        if lock.is_file() and read(lock).get('pid') == os.getpid():
            lock.unlink()


def G13_records(records):
    return list({item['path']: item for item in records}.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--stage', choices=('pilot', 'full'), required=True)
    parser.add_argument('--operation', choices=('baseline', 'combine', 'collect'), required=True)
    parser.add_argument('--tissue', choices=('leaf', 'kernel'))
    parser.add_argument('--target')
    parser.add_argument('--scheme', choices=('random', 'genetic'))
    parser.add_argument('--outer-fold', type=int)
    parser.add_argument('--labels', choices=('L1', 'L2'), default='L1')
    args = parser.parse_args()
    args.debug_single_candidate = False
    args.family = POST_FAMILIES.get(args.operation, 'collect')
    if args.operation != 'collect' and any(getattr(args, key) is None for key in ('tissue', 'target', 'scheme', 'outer_fold')):
        parser.error('baseline/combine require --tissue --target --scheme --outer-fold')
    try:
        with threadpool_limits(limits=1):
            paths = load_paths(args.paths)
            result = collect_all(paths, args.stage) if args.operation == 'collect' else run_operation(paths, args, args.operation)
    except WaitingDependency as error:
        print(json.dumps(dict(status='waiting_dependency', reason=str(error)), ensure_ascii=True))
        return 3
    print(json.dumps(plain({key: result[key] for key in ('status', 'fingerprint', 'checkpoint', 'registry',
                     'seconds_total', 'cpu_seconds_total', 'model_dataset_count') if key in result}), ensure_ascii=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
