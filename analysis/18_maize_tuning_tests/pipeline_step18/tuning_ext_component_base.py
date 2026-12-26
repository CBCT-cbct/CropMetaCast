"""Shared prediction-only component plumbing. Importing this module does no I/O.

Task B provides initialized fixed dependencies: E-R12 modules must come from
the hash-checked container runtime_v3; E-R16 modules from the fixed input map.
This module never calls the step12 execute() entry point, which computes
outer performance. Training criteria stay in memory and are not serialized.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def allowed_write(path, paths):
    candidate = Path(path).resolve()
    names = ('SRV18_container',) if os.name != 'nt' else ('OUT18', 'EXT18')
    for name in names:
        root = Path(paths[name]).resolve()
        if candidate == root or root in candidate.parents:
            return candidate
    raise PermissionError('Output outside the step18 write roots')


def atomic_json(path, value, paths):
    path = allowed_write(path, paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def require_execution(paths, environment):
    """Task A never calls this; B authorization and environment are explicit."""
    from tuning_ext_common import require_stage
    require_stage('B', paths=paths)
    if environment == 'E-R12':
        if os.name == 'nt' or not str(Path(sys.executable).resolve()).startswith(
                '/root/rivermind-data/cubic_step12_20261028/venv/'):
            raise RuntimeError('E1 requires the mgt step12 container interpreter')
        if os.getpriority(os.PRIO_PROCESS, 0) < 19:
            os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
        temp = Path(paths['SRV18_container']) / 'tmp'
    else:
        if os.name != 'nt' or Path(sys.executable).resolve() != Path(paths['MAIZE_PY']).resolve():
            raise RuntimeError('E-R16 requires the configured local MAIZE_PY')
        temp = Path(paths['EXT18']) / 'tmp'
    allowed_write(temp, paths).mkdir(parents=True, exist_ok=True)
    for key in ('TMP', 'TEMP', 'TMPDIR'):
        os.environ[key] = str(temp)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '1'


@contextlib.contextmanager
def quiet_fitting():
    """Never forward fixed fitting diagnostics to a log or terminal."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def assert_scope(fold):
    train, evaluation, outer = (np.asarray(fold[k]) for k in
                               ('train_rows', 'eval_rows', 'outer_test_rows'))
    if len(np.unique(train)) != len(train) or len(np.unique(evaluation)) != len(evaluation):
        raise AssertionError('Duplicate fit/evaluation rows')
    if np.intersect1d(train, evaluation).size or np.intersect1d(train, outer).size:
        raise AssertionError('Validation or outer-test rows entered training')
    if fold.get('inner_fold') is not None and np.intersect1d(evaluation, outer).size:
        raise AssertionError('Outer-test rows entered inner selection')


def inner_criterion(fold, prediction):
    """In-memory fitting criterion only; no caller may persist this return."""
    assert_scope(fold)
    if fold.get('inner_fold') is None:
        raise AssertionError('An outer fold cannot be scored before unblinding')
    scale = float(np.std(fold['y_train']))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate inner training-label scale')
    pred, truth = np.asarray(prediction), np.asarray(fold['y_eval'])
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError('Invalid inner prediction shape or values')
    return float(np.mean(((truth - pred) / scale) ** 2))


def assemble(reference, outer, inner, inner_predictions, prediction, params,
             metadata, one_se=None, label_tolerance=1e-9):
    """Build the step12 checkpoint schema, retaining its shared L1 labels.

    reference is the same-cell blind-fetched G1 checkpoint. coretrain_y_outer
    retains reference L1 labels; actual outer fitting labels and rows are kept
    in tuning_ext_train_y_outer/train_rows, so L3 row exclusions are unambiguous.
    """
    assert_scope(outer)
    core = np.asarray(reference['core_train_rows'])
    if not np.array_equal(outer['core_train_rows'], core):
        raise AssertionError('Core row order differs from the step12 reference')
    for key in ('eval_rows', 'eval_ids'):
        if not np.array_equal(outer[key], reference[key]):
            raise AssertionError('Outer evaluation rows/IDs differ from the reference')
    if not np.allclose(outer['y_eval'], reference['y_eval'], atol=label_tolerance, rtol=0):
        raise AssertionError('Recomputed outer L1 labels differ')
    positions = {int(row): i for i, row in enumerate(core)}
    oof = np.full(len(core), np.nan)
    seen = np.zeros(len(core), dtype=int)
    assignments = np.full(len(core), -1, dtype=int)
    for k, (fold, pred) in enumerate(zip(inner, inner_predictions)):
        assert_scope(fold)
        at = np.array([positions[int(row)] for row in fold['eval_rows']], dtype=int)
        if not np.allclose(fold['y_eval'], np.asarray(reference['oof_y_eval'])[at],
                           atol=label_tolerance, rtol=0):
            raise AssertionError('Recomputed inner L1 labels differ')
        oof[at], assignments[at] = pred, k
        seen[at] += 1
    if len(inner) != 6 or not np.all(seen == 1) or not np.isfinite(oof).all():
        raise AssertionError('Six OOF predictions do not cover each core row once')
    if not np.array_equal(assignments, reference['inner_fold_index']):
        raise AssertionError('Inner-fold assignment differs from step12')
    if np.asarray(prediction).shape != np.asarray(reference['pred']).shape or not np.isfinite(prediction).all():
        raise AssertionError('Invalid outer prediction shape or values')
    copied = ('eval_rows', 'eval_ids', 'y_eval', 'core_train_rows', 'core_train_ids',
              'inner_fold_index', 'oof_y_eval', 'coretrain_y_outer', 'targets')
    output = {key: np.asarray(reference[key]).copy() for key in copied}
    output.update(pred=np.asarray(prediction), oof=oof, train_rows=np.asarray(outer['train_rows']),
                  tuning_ext_train_y_outer=np.asarray(outer['y_train']),
                  selected_params_json=np.asarray(json.dumps(params, sort_keys=True)),
                  tuning_ext_meta_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    if one_se is None:
        one_se = dict(pred=prediction, oof=oof, params=params)
    output.update(one_se_pred=np.asarray(one_se['pred']), one_se_oof=np.asarray(one_se['oof']),
                  one_se_oof_y_eval=output['oof_y_eval'].copy(),
                  one_se_params_json=np.asarray(json.dumps(one_se['params'], sort_keys=True)))
    h = hashlib.sha256()
    for key in sorted(output):
        h.update(key.encode()); h.update(output[key].tobytes())
    output['fingerprint'] = np.asarray(h.hexdigest())
    return output


def save_checkpoint(directory, arrays, paths, cpu_seconds=None):
    directory = allowed_write(directory, paths)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'checkpoint.npz'
    done_path = directory / 'done.json'
    fp = str(arrays['fingerprint'])
    if done_path.exists():
        old = json.loads(done_path.read_text(encoding='utf-8'))
        if old.get('fingerprint') != fp or old.get('checkpoint_sha256') != digest(checkpoint):
            raise RuntimeError('Existing component fingerprint/checksum differs')
        return old
    temp = checkpoint.with_name(f'checkpoint.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp, **arrays)
    os.replace(temp, checkpoint)
    record = dict(status='complete', fingerprint=fp, checkpoint_sha256=digest(checkpoint),
                  cpu_seconds=cpu_seconds, completed_unix=time.time(), outer_metrics_computed=False)
    atomic_json(done_path, record, paths)
    return record


def frozen_search(data, args, runtime, *, extended, label_transform=None, paths):
    """Adapt verified tuning_run_unit.UnitFits, preserving its complete grid math.

    runtime is the imported, server-hash-verified tuning_run_unit module. The
    locked TuningEngine receives no RecordSink. Only predictions/configs leave
    this function. Caller supplies args with original unit_id for seed parity.
    """
    require_execution(paths, 'E-R12')
    allowed_write(data.cache_dir, paths)
    if args.family not in ('G1', 'T1'):
        raise ValueError('Only locked G1 and T1 searches are permitted here')
    fold_cache = {}
    def get_adapted_fold(inner):
        if inner not in fold_cache:
            fold = data.fold(args.tissue, args.target, args.scheme, args.outer_fold,
                             'L1', inner, genotype_extended=extended)
            if label_transform is not None:
                fold = label_transform(fold)
            assert_scope(fold)
            fold_cache[inner] = fold
        return fold_cache[inner]
    class AdaptedFits(runtime.UnitFits):
        def get_fold(self, inner):
            return get_adapted_fold(inner)
    initial = [get_adapted_fold(k) for k in range(6)]
    axes, fixed = runtime.grid_spec(args.family,
                                    max_components=min(len(f['train_rows']) for f in initial) - 1)
    attempt = allowed_write(Path(paths['SRV18_container']) / 'component_work', paths)
    fitter = AdaptedFits(data, args, {'cache': attempt / 'cache'}, attempt, None, axes)
    unit = runtime.Unit(args.tissue, args.target, args.scheme, args.outer_fold,
                        args.family, args.unit_id)
    with quiet_fitting():
        engine = runtime.TuningEngine(unit, fitter.scopes, fitter.callback,
                                      simplicity_key=runtime.simplicity, record_callback=None)
        result = engine.grid(axes, fixed=fixed)
        selected = result['selected']
        params, one_params = selected['params'], selected['one_se_params']
        if one_params is None:
            raise RuntimeError('Locked search did not produce its required one-SE configuration')
        best = runtime.chosen_record(result, params)
        sensitive = runtime.chosen_record(result, one_params)
        outer = fitter.get_fold(None)
        main = fitter.replay_and_refit(params, best['trial_id'], runtime.iteration_median(best), outer, 'selected')
        one = fitter.replay_and_refit(one_params, sensitive['trial_id'], runtime.iteration_median(sensitive), outer, 'one_se')
        replay_diff = max(abs(a['inner_loss'] - b) for a, b in zip(main['inner_details'], best['inner_losses']))
        if replay_diff > 1e-7:
            raise AssertionError('Locked search replay differs from the selected trial')
    # Explicit allowlist: never serialize result, engine.records or fit metadata.
    answer = dict(pred=main['pred'], oof=main['oof'], params=dict(params), outer=outer,
                  inner=fitter.inner, one_se=dict(pred=one['pred'], oof=one['oof'], params=dict(one_params)))
    engine.records.clear()
    del result, main, one, best, sensitive, selected
    return answer


def search_checkpoint(reference, result, metadata):
    core = np.asarray(reference['core_train_rows'])
    index = {int(row): i for i, row in enumerate(core)}
    predictions = [result['oof'][[index[int(r)] for r in fold['eval_rows']]]
                   for fold in result['inner']]
    return assemble(reference, result['outer'], result['inner'], predictions,
                    result['pred'], result['params'], metadata, one_se=result['one_se'])
