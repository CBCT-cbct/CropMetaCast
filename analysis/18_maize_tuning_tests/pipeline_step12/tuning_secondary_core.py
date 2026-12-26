"""Independent secondary controls; never changes the primary step12 runtime.

``run_secondary_core(data, target, scheme, outer_fold, kind)`` returns the same
row/label contract as tuning_secondary_t. leaf_linear returns three such records
under ``models``. Other kinds return one record, with a one-item ``models`` map
omitted to avoid duplicating large audit payloads. Optional ``runtime`` (or
data.secondary_runtime) supplies Rscript, R library and work/cache locations.

The FE control preserves fixed FE/GWAS solvers and configuration, but fits L1
again on each inner training set. It is intentionally named foldlocal, and is
not an exact historical-pipeline reproduction. The leaf components preserve
the explicitly audited historical label convention of run_baseline.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from g2_frozen import sha256
from tuning_data import LEAF_TARGETS, KERNEL_TARGETS, assert_disjoint, row_hash
from tuning_baselines import (run_baseline, _positions, _fe_modules,
                           _MappedGenotypes, FE_THRESHOLD)


KINDS = ('leaf_linear', 'kernel_frozen_FE', 'kernel_default_BayesB')
LEAF_MODELS = {'T1_oldgrid': 'ridge_full_T', 'GE4_oldgrid': 'GE4_gblup_ext',
               'GE5_oldgrid': 'GE5_rkhs_ext'}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def _slug(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('_')


def _base_record(fold, model):
    return dict(status='completed', tissue=fold['tissue'], target=fold['target'],
        scheme=fold['scheme'], outer_fold=int(fold['outer_fold']), label='L1', model=model,
        eval_rows=fold['eval_rows'].copy(), eval_ids=np.asarray(fold['eval_ids'], str),
        y_eval=fold['y_eval'].copy(), core_train_rows=fold['core_train_rows'].copy(),
        core_train_ids=np.asarray(fold['train_ids'], str), train_rows=fold['train_rows'].copy(),
        targets=np.asarray([fold['target']], str))


def _scope(fold):
    assert_disjoint(fold['train_rows'], fold['eval_rows'], fold['outer_test_rows'],
                    inner=fold['inner_fold'] is not None)
    return dict(inner_fold=fold['inner_fold'], training_rows=fold['train_rows'].tolist(),
        evaluation_rows=fold['eval_rows'].tolist(), outer_test_rows=fold['outer_test_rows'].tolist(),
        training_rows_sha256=row_hash(fold['train_rows']),
        evaluation_rows_sha256=row_hash(fold['eval_rows']),
        training_labels_sha256=hashlib.sha256(np.asarray(fold['y_train'], '<f8').tobytes()).hexdigest(),
        fit_excludes_current_evaluation=True, fit_excludes_outer_test=True,
        evaluation_labels_received=False)


def _leaf_linear(data, target, scheme, outer_fold):
    baseline = run_baseline(data, 'leaf', target, scheme, outer_fold)
    outer = data.fold('leaf', target, scheme, outer_fold, 'L1')
    extended = data.fold('leaf', target, scheme, outer_fold, 'L1', genotype_extended=True)
    models = {}
    for name, component_name in LEAF_MODELS.items():
        component = baseline['components'][component_name]
        result = _base_record(outer, name)
        result.update(pred=component['pred'].copy(), oof=component['inner_oof'].copy(),
            oof_y_eval=baseline['core_y_train'].copy(), selections=component['selections'],
            train_rows=(outer if name == 'T1_oldgrid' else extended)['train_rows'].copy(),
            audit=dict(baseline['audit'], component=component_name,
                historical_component_control=True, exact_historical_label_convention=True,
                strict_current_inner_label_scope=False,
                label_scope=('T parameter tuning refits inner L1; selected OOF refits use outer L1 subsets, fixed rule'
                             if name == 'T1_oldgrid' else
                             'G parameter tuning and selected OOF refits use outer extended L1 subsets, fixed rule'),
                applicability='Secondary historical-component comparison only; not a strict foldlocal G4 model',
                outer_test_labels_received=False, actual_primary_tests_run=0,
                gate4_complete=False, shared_runtime_caches_unchanged=True))
        models[name] = result
    return dict(status='completed', kind='leaf_linear', tissue='leaf', target=target,
        scheme=scheme, outer_fold=int(outer_fold), label='L1', models=models,
        eval_rows=outer['eval_rows'].copy(), eval_ids=np.asarray(outer['eval_ids'], str),
        y_eval=outer['y_eval'].copy(), core_train_rows=outer['train_rows'].copy(),
        core_train_ids=np.asarray(outer['train_ids'], str),
        audit=dict(secondary_only=True, source='tuning_baselines.run_baseline.components',
                   strict_current_inner_label_scope=False))


def _kernel_fe(data, target, scheme, outer_fold):
    outer = data.fold('kernel', target, scheme, outer_fold, 'L1')
    fe, gwas = _fe_modules(data)
    rt, K, G = data.rt, data.K['kernel'], _MappedGenotypes(data, 'kernel')
    chrom, pos = np.asarray(data.chrom_pos).T
    alphas = np.asarray(rt.km.G_ALPHAS, float)
    scans, fit_scopes = [], []

    def discover(fold):
        scope = _scope(fold)
        rows, truth = fold['train_rows'], fold['y_train']
        assert np.isfinite(truth).all()
        raw = np.asarray(G[rows], dtype=np.float32)
        frequency = np.nanmean(raw, axis=0) / 2
        keep = np.flatnonzero(np.minimum(frequency, 1-frequency) >= .05)
        subK, intercept = K[np.ix_(rows, rows)], np.ones((len(rows), 1))
        null = gwas.lmm_null(truth, subK, intercept)
        assert null['mask'].all() and null['n'] == len(rows)
        partial = gwas.gls_scan(truth, raw[:, keep], subK, intercept, null=null)
        scan = {name: np.full(G.shape[1], np.nan) for name in partial}
        for name in partial:
            scan[name][keep] = partial[name]
        leads = fe.clump(scan, G, rows, chrom, pos, FE_THRESHOLD)
        fit_scopes.append(scope)
        scans.append(dict(scope, threshold=FE_THRESHOLD, n_maf_pass=len(keep),
            h2=float(null['h2']), marker_indices=leads,
            markers=np.asarray(data.marker_names)[leads].tolist(),
            pvalues=scan['p'][leads].tolist(),
            label_scope='L1 fitted on this actual training set only',
            lead_discovery_and_LD_rows=rows.tolist(), current_evaluation_labels_used=False))
        return leads

    core = outer['train_rows']
    prediction_grid = np.full((len(alphas), len(core)), np.nan)
    truth = np.full(len(core), np.nan)
    inner_index = np.full(len(core), -1, int)
    for k in range(6):
        fold = data.fold('kernel', target, scheme, outer_fold, 'L1', inner_fold=k)
        positions = _positions(core, fold['eval_rows'])
        assert np.all(inner_index[positions] == -1), 'Repeated FE inner validation row'
        leads = discover(fold)
        prediction_grid[:, positions] = fe.fe_grid(rt.km, K, fold['train_rows'],
            fold['eval_rows'], fold['y_train'], G, leads, alphas)
        truth[positions] = fold['y_eval']
        inner_index[positions] = k
    assert np.isfinite(prediction_grid).all() and np.isfinite(truth).all()
    assert np.all(inner_index >= 0), 'Incomplete FE OOF row coverage'
    losses = np.mean((prediction_grid-truth[None, :])**2, axis=1)
    selected = min(range(len(alphas)), key=lambda j: (losses[j], -alphas[j]))
    alpha = float(alphas[selected])
    leads = discover(outer)
    prediction = fe.fe_grid(rt.km, K, outer['train_rows'], outer['eval_rows'],
                           outer['y_train'], G, leads, [alpha])[0]
    result = _base_record(outer, 'G11_oldgrid_foldlocal')
    result.update(pred=prediction, oof=prediction_grid[selected], oof_y_eval=truth,
        inner_fold_index=inner_index,
        selections=dict(alpha=alpha, threshold=FE_THRESHOLD, alpha_grid=alphas.tolist(),
            selected_index=selected, inner_mse=float(losses[selected]),
            grid_inner_mse=losses.tolist(), outer_leads=leads, scans=scans,
            inner_loss_per_fold=[float(np.mean((prediction_grid[selected, inner_index == k]
                                                -truth[inner_index == k])**2)) for k in range(6)],
            fixed_configuration=True, old_alpha_grid=True, outer_test_labels_used_for_selection=False),
        audit=dict(secondary_only=True, model_fit_scopes=fit_scopes,
            label_scope='Every inner L1 is re-fitted on actual inner training; outer shared L1 evaluation',
            change_from_historical_runner='Historical FE used outer L1 subsets in inner fits. This control re-fits inner L1, preserving the fixed historical FE threshold, clumping and GBLUP alpha grid; it is not exact historical-pipeline reproduction.',
            genotype_scope='MAF .05, GWAS and LD on each actual training set; fixed inherited K',
            FE_config=dict(threshold=FE_THRESHOLD, max_leads=5, physical_window_bp=2000000,
                           ld_window_bp=10000000, ld_r2=.1),
            selection_loss='Pooled unstandardized MSE over six inner validation folds; exact old tie favors higher alpha',
            outer_test_labels_received=False, shared_runtime_caches_unchanged=True,
            frozen_sources={k:v for k,v in rt.sources.items() if k.startswith('tuning_baseline_frozen_')},
            actual_primary_tests_run=0, gate4_complete=False))
    return result


def prepare_default_bayesb_genotypes(data, cache_dir=None):
    """One shared stride-2 input, rather than one matrix per model fit.

    The fixed R reader requires little-endian f32 in column-major order. The
    file is immutable and reused by every target/fold, so no per-fit f64 files
    need archiving or deleting. Its source, row map and content are hashed.
    """
    cache_dir = Path(cache_dir or data.cache_dir/'secondary_default_bayesb')
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = np.asarray(data.genotype_rows['kernel'], int)
    markers = np.arange(0, data.G.shape[1], 2, dtype=int)
    signature = dict(schema='step12_secondary_default_bayesb_genotype_v1',
        source_sha256=data.genotype_mmap['source_sha256'],
        row_map_sha256=row_hash(rows), marker_indices_sha256=row_hash(markers),
        n_rows=len(rows), n_markers=len(markers), stride=2,
        dtype='<f4', order='F', ids_sha256=hashlib.sha256(
            '\n'.join(np.asarray(data.kernel_ids, str)).encode('utf-8')).hexdigest())
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    path, manifest = cache_dir/(key+'.f32'), cache_dir/(key+'.json')
    lock = cache_dir/(key+'.lock')

    def verify():
        doc = json.loads(manifest.read_text(encoding='utf-8'))
        assert doc['signature'] == signature, 'BayesB shared input source mapping changed'
        assert path.stat().st_size == len(rows)*len(markers)*4 == doc['bytes']
        assert sha256(path) == doc['sha256'], 'BayesB shared input hash mismatch'
        return dict(doc, path=str(path), manifest_path=str(manifest),
                    manifest_sha256=sha256(manifest))

    if path.exists() and manifest.exists():
        return verify()
    deadline, owned = time.monotonic()+180, False
    while not owned:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            owned = True
        except FileExistsError:
            if path.exists() and manifest.exists():
                return verify()
            if time.monotonic() >= deadline:
                raise TimeoutError('Secondary BayesB genotype preparation lock remains: '+str(lock))
            time.sleep(.2)
    try:
        if not (path.exists() and manifest.exists()):
            temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
            with temporary.open('wb') as handle:
                for start in range(0, len(markers), 1024):
                    block = np.asarray(data.G[np.ix_(rows, markers[start:start+1024])], dtype='<f4')
                    block.T.tofile(handle)
                handle.flush()
                os.fsync(handle.fileno())
            assert temporary.stat().st_size == len(rows)*len(markers)*4
            digest = sha256(temporary)
            os.replace(temporary, path)
            _write_json(manifest, dict(signature=signature, sha256=digest,
                                      bytes=path.stat().st_size, immutable_shared_input=True))
        return verify()
    finally:
        lock.unlink()


def _bayesb(data, target, scheme, outer_fold, runtime, prepare_only):
    outer = data.fold('kernel', target, scheme, outer_fold, 'L1')
    scope = _scope(outer)
    source = data.rt.observe(data.project/'reports/step11_20261025/kernel_loci/scripts/fit_bayesb.R')
    source_hash = sha256(source)
    plan_path = data.rt.observe(data.project/'reports/step11_20261025/kernel_loci/bayesb_runtime_plan.json')
    historical_plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    for key, expected in dict(marker_stride=2, nIter=6000, burnIn=1000, thin=5,
                              default_priors=True, seed_rule='20261025 + outer fold').items():
        assert historical_plan[key] == expected, 'Fixed BayesB runtime-plan mismatch: '+key
    genotype = prepare_default_bayesb_genotypes(data, runtime.get('genotype_cache'))
    root = Path(runtime.get('work_root', data.cache_dir/'secondary_default_bayesb_units'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+f'_{os.getpid()}'
    dest = root/_slug(target)/scheme/f'outer_{outer_fold:02d}'/stamp
    dest.mkdir(parents=True, exist_ok=False)
    table = pd.concat([pd.DataFrame(dict(row=outer['train_rows'], line=outer['train_ids'],
        role='train', y=outer['y_train'])), pd.DataFrame(dict(row=outer['eval_rows'],
        line=outer['eval_ids'], role='test', y=np.nan))], ignore_index=True)
    assert table.loc[table.role == 'test', 'y'].isna().all()
    fold_path = dest/'fold.csv'
    table.to_csv(fold_path, index=False, float_format='%.17g', encoding='utf-8')
    # Round-trip precision and test-label absence are checked before R sees it.
    reread = pd.read_csv(fold_path, dtype={'line': str}, float_precision='round_trip')
    assert np.array_equal(reread.loc[reread.role == 'train', 'y'], outer['y_train'])
    assert reread.loc[reread.role == 'test', 'y'].isna().all()
    executable = runtime.get('rscript') or shutil.which('Rscript')
    library = runtime.get('r_library') or runtime.get('rlib')
    if not prepare_only and not executable:
        raise FileNotFoundError('Set runtime.rscript to the installed Rscript executable')
    if not prepare_only and not library:
        query = subprocess.run([str(executable), '--vanilla', '-e',
            'cat(dirname(find.package("BGLR")))'], capture_output=True, text=True, check=True)
        library = query.stdout.strip()
        if not Path(library).is_dir():
            raise FileNotFoundError('R did not return a library containing BGLR')
    seed = 20261025+int(outer_fold)
    command = [str(executable or '<RSCRIPT>'), '--vanilla', str(source),
        str(library or '<R_LIBRARY_CONTAINING_BGLR>'), genotype['path'],
        str(genotype['signature']['n_rows']), str(genotype['signature']['n_markers']),
        str(fold_path), str(dest), str(seed)]
    audit = dict(secondary_only=True, model_fit_scopes=[scope], frozen_R_source=str(source),
        frozen_R_source_sha256=source_hash, genotype_input=genotype,
        historical_runtime_plan=str(plan_path), historical_runtime_plan_sha256=sha256(plan_path),
        fold_input=str(fold_path), fold_input_sha256=sha256(fold_path), command=command,
        configuration=dict(model='BayesB', nIter=6000, burnIn=1000, thin=5, stride=2,
                           default_priors=True, seed=seed),
        preprocessing='Fixed R: training-column mean imputation and centering; no MAF filter and no SD scaling',
        prior_arguments='Only model=BayesB is specified in ETA; R2, probIn, shape/rate and all priors use installed BGLR defaults',
        label_scope='Shared outer L1; no hyperparameter tuning and no inner OOF required',
        outer_test_labels_received=False, inner_oof_available=False,
        storage='One immutable content-audited shared stride2 f32 input reused by all fits; no per-fit genotype matrices on disk; labels, manifests, chain files and failed attempts retained',
        historical_seed_rule='20261025 + outer fold',
        convergence_scope='Historical fixed MCMC budget control; primary G5 convergence gate is not asserted',
        actual_primary_tests_run=0, gate4_complete=False, work_dir=str(dest))
    _write_json(dest/'input_manifest.json', audit)
    result = _base_record(outer, 'BayesB_default_old')
    result.update(kind='kernel_default_BayesB', oof=None, oof_y_eval=None, selections=dict(
        fixed_configuration=True, tuned=False, configuration=audit['configuration']), audit=audit)
    if prepare_only:
        result['status'] = 'prepared'
        result['pred'] = None
        return result
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[name] = '1'
    env['R_LIBS_USER'] = str(library)
    started = time.monotonic()
    with (dest/'R.log').open('w', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
            cwd=dest, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    job = dict(returncode=process.returncode, elapsed_seconds=time.monotonic()-started,
               Rscript=str(executable), R_library=str(library))
    _write_json(dest/'job.json', job)
    if process.returncode != 0:
        raise RuntimeError(f'Fixed default BayesB failed; all inputs retained at {dest}')
    predictions = pd.read_csv(dest/'predictions.csv')
    details = pd.read_csv(dest/'fit_details.csv').iloc[0].to_dict()
    assert np.array_equal(predictions.row.to_numpy(int), outer['eval_rows'])
    assert np.isfinite(predictions.pred).all()
    for name, expected in dict(n_train=len(outer['train_rows']), n_test=len(outer['eval_rows']),
            n_markers=genotype['signature']['n_markers'], nIter=6000, burnIn=1000, thin=5, seed=seed).items():
        assert int(details[name]) == expected, 'Fixed BayesB fit-details mismatch: '+name
    assert 'BAYESB_COMPLETED' in (dest/'R.log').read_text(encoding='utf-8', errors='replace')
    assert sha256(source) == source_hash and sha256(fold_path) == audit['fold_input_sha256']
    result['pred'] = predictions.pred.to_numpy(float)
    result['audit'].update(fit_details=details, job=job,
        cpu_time_scope='Python process CPU only; R wall time is recorded separately in job/fit_details',
        predictions_sha256=sha256(dest/'predictions.csv'), fit_details_sha256=sha256(dest/'fit_details.csv'))
    _write_json(dest/'verified_result.json', result['audit'])
    return result


def run_secondary_core(data, target, scheme, outer_fold, kind, *, runtime=None,
                       prepare_only=False, output_dir=None):
    """Run only the requested secondary control; all scientific eval labels are L1.

    BayesB prepare_only returns status='prepared', pred=None and an audited R
    command/input manifest. Such an object is not a completed prediction record.
    ``output_dir`` optionally persists arrays and metadata through the helper.
    """
    if kind not in KINDS:
        raise ValueError('Unknown secondary kind: '+str(kind))
    tissue = 'leaf' if kind == 'leaf_linear' else 'kernel'
    if target not in (LEAF_TARGETS if tissue == 'leaf' else KERNEL_TARGETS):
        raise ValueError('Secondary target outside its prescribed tissue')
    if scheme not in ('random', 'genetic') or not 0 <= int(outer_fold) < 7:
        raise ValueError('Secondary effective design requires random/genetic and folds 0..6')
    if prepare_only and kind != 'kernel_default_BayesB':
        raise ValueError('prepare_only applies only to the external R control')
    started, cpu_start = time.perf_counter(), time.process_time()
    if kind == 'leaf_linear':
        result = _leaf_linear(data, target, scheme, int(outer_fold))
    elif kind == 'kernel_frozen_FE':
        result = _kernel_fe(data, target, scheme, int(outer_fold))
    else:
        options = dict(getattr(data, 'secondary_runtime', {}))
        options.update(runtime or {})
        result = _bayesb(data, target, scheme, int(outer_fold), options, prepare_only)
    reference = data.fold(tissue, target, scheme, int(outer_fold), 'L1')
    for record in result.get('models', {result.get('model', kind): result}).values():
        assert np.array_equal(record['eval_rows'], reference['eval_rows'])
        assert np.array_equal(record['y_eval'], reference['y_eval'])
        if record['status'] == 'completed':
            assert record['pred'].shape == reference['y_eval'].shape and np.isfinite(record['pred']).all()
        record['audit']['script_sha256'] = sha256(__file__)
    result.update(kind=kind)
    result['audit'].update(seconds_total=time.perf_counter()-started,
                          cpu_seconds_total=time.process_time()-cpu_start,
                          script_sha256=sha256(__file__))
    if output_dir is not None:
        persist_secondary_core(result, output_dir)
    return result


def persist_secondary_core(result, output_dir):
    """Persist each control separately without creating a primary completion file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for model, record in result.get('models', {result.get('model', result['kind']): result}).items():
        dest = output_dir/model
        dest.mkdir(parents=True, exist_ok=True)
        array_keys = [key for key, value in record.items() if isinstance(value, np.ndarray)]
        arrays = {key: record[key] for key in array_keys}
        checkpoint = dest/'secondary_checkpoint.npz'
        temp = dest/f'secondary_checkpoint.{os.getpid()}.tmp.npz'
        np.savez_compressed(temp, **arrays)
        os.replace(temp, checkpoint)
        metadata = {key:value for key,value in record.items() if key not in array_keys}
        metadata.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                        array_keys=array_keys, secondary_only=True)
        _write_json(dest/'secondary_metadata.json', metadata)
        receipts[model] = dict(path=str(dest/'secondary_metadata.json'),
            metadata_sha256=sha256(dest/'secondary_metadata.json'), status=record['status'])
    _write_json(output_dir/'secondary_core_receipt.json', dict(kind=result['kind'], models=receipts))
    return receipts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--scheme', choices=['random', 'genetic'], required=True)
    parser.add_argument('--outer-fold', type=int, required=True)
    parser.add_argument('--kind', choices=KINDS, required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    paths = json.loads(Path(args.paths).read_text(encoding='utf-8-sig'))
    from tuning_data import step12Data
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        data = step12Data(paths['project'], paths['data'], paths['design'], paths['cache'])
        result = run_secondary_core(data, args.target, args.scheme, args.outer_fold, args.kind,
            runtime=paths.get('secondary_runtime', paths), prepare_only=args.prepare_only,
            output_dir=args.output_dir)
    print(json.dumps(dict(status=result['status'], kind=args.kind, output_dir=args.output_dir)))


if __name__ == '__main__':
    main()
