"""One audited step12 tissue/target/scheme/outer-fold/family unit.

Full stage requires all five gates. Pilot uses the complete fixed search;
--debug-single-candidate is stored separately and never counts as a full pilot.
Only completed, fingerprint-matching unit checkpoints are reused. Interrupted
attempts remain immutable and a subsequent attempt starts in a new directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
from threadpoolctl import threadpool_limits
from tuning_data import step12Data, LEAF_TARGETS, KERNEL_TARGETS, L2_TARGETS
from tuning_features import FeatureBuilder
from tuning_tuning import (CandidateUnavailable, FoldResult, FoldScope, RecordSink,
                        TuningEngine, Unit, canonical, normalized_mse, write_tuning_outputs)
from tuning_grid_models import fit_grid
from tuning_search_spec import grid_spec, optuna_spec, split_params, simplicity

GRID_FAMILIES = {'T1', 'T2', 'T3', 'G1', 'G1_grid', 'G2', 'G3', 'G4', 'G5', 'G11', 'G12', 'C1'}
GRID_BACKENDS = {'T1', 'T2', 'T3', 'T4', 'T5', 'G1', 'G1_grid', 'G2', 'G3', 'G4'}
ITERATIVE = {'T6', 'T7', 'T10', 'T11', 'G6', 'G7', 'G10'}
SPECIAL = {'G5', 'G11', 'G12'}
VALID_FAMILIES = {f'T{i}' for i in range(1, 12)} | {f'G{i}' for i in range(1, 14)} | {'G1_grid', 'C1'}


class WaitingDependency(RuntimeError):
    pass


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(plain(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def fingerprint(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def slug(value):
    return re.sub(r'[^\w.-]+', '_', str(value)).strip('_') or 'empty'


def load_paths(path):
    values = read(path)
    required = ('project', 'data', 'out', 'cache', 'design')
    missing = [name for name in required if name not in values]
    if missing:
        raise ValueError('paths.json missing: ' + ', '.join(missing))
    for name in required:
        values[name] = Path(values[name]).resolve()
    values['gates'] = Path(values.get('gates', values['out'] / 'gates.json')).resolve()
    values['input_manifest'] = Path(values.get('input_manifest', values['out'] / 'input_manifest.json')).resolve()
    deps = values.get('python_deps')
    if deps:
        sys.path.insert(0, str(Path(deps).resolve()))
    return values


def gate_check(paths, stage):
    if stage != 'full':
        return dict(required=False, stage=stage, all_passed=False)
    if not paths['gates'].is_file():
        raise RuntimeError('Full run refused: G1-G5 gates.json is absent')
    content = read(paths['gates'])
    gates = content.get('gates', content)
    if isinstance(gates, list):
        gates = {str(item.get('gate', item.get('name', ''))): item for item in gates}
    checked = {}
    for name in ('G1', 'G2', 'G3', 'G4', 'G5'):
        item = gates.get(name) if isinstance(gates, dict) else None
        checked[name] = (isinstance(item, dict) and
                         (item.get('status') in ('pass', 'passed') or item.get('passed') is True))
    if not all(checked.values()):
        raise RuntimeError('Full run refused: gates not passed: ' + ', '.join(k for k, v in checked.items() if not v))
    return dict(required=True, all_passed=True, checks=checked, path=str(paths['gates']), sha256=sha(paths['gates']))


def unit_directory(paths, args, family=None):
    category = 'debug' if args.debug_single_candidate else args.stage
    return (paths['out'] / 'units' / category / args.tissue / slug(args.target) / args.scheme
            / args.labels / f'outer_{args.outer_fold:02d}' / (family or args.family))


def verify_inputs(paths):
    manifest = read(paths['input_manifest'])
    checked = []
    for row in manifest['records']:
        original = row['path'].replace('\\', '/')
        if original.startswith('data/cubic/'):
            local = paths['data'] / original.split('data/cubic/', 1)[1]
        elif original.startswith('maize_project/'):
            local = paths['project'] / original.split('maize_project/', 1)[1]
        else:
            raise ValueError('Unmapped manifest input: ' + original)
        if not local.is_file() or sha(local) != row['actual_sha256']:
            raise RuntimeError('Input inventory integrity failure: ' + str(local))
        checked.append(dict(original_path=original, sha256=row['actual_sha256']))
    design = paths['design'] / 'effective' if (paths['design'] / 'effective').is_dir() else paths['design']
    for path in sorted(design.glob('*')):
        if path.is_file() and path.suffix in ('.json', '.csv', '.md'):
            checked.append(dict(design_file=path.name, sha256=sha(path)))
    return dict(files=checked, signature=fingerprint(checked), manifest_sha256=sha(paths['input_manifest']))


def source_hashes(family):
    names = ['tuning_run_unit.py', 'tuning_data.py', 'g2_frozen.py', 'tuning_features.py',
             'tuning_tuning.py', 'tuning_search_spec.py', 'tuning_grid_models.py']
    if family not in GRID_BACKENDS | SPECIAL | {'G13', 'C1'}:
        names.append('tuning_estimators.py')
    if family in SPECIAL:
        names.append('tuning_special.py')
    if family == 'G5':
        names.append('tuning_bglr.R')
    if family == 'C1':
        names.append('tuning_combine.py')
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def environment_versions():
    versions = dict(python=sys.version)
    for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'optuna', 'lightgbm', 'xgboost', 'torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == 'xgboost':
                try:
                    versions[name] = importlib.metadata.version('xgboost-cpu')
                except importlib.metadata.PackageNotFoundError:
                    versions[name] = None
            else:
                versions[name] = None
    return versions


def cpu_clock():
    """Main process plus completed child CPU; unavailable as a total on Windows."""
    try:
        import resource
    except ImportError:
        return None
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def dependency(paths, args, inputs):
    if args.family not in {'G11', 'G12', 'C1'}:
        return None
    families = ('T1', 'G1') if args.family == 'C1' else ('G1',)
    dependencies = {family: read_dependency(paths, args, inputs, family) for family in families}
    return dependencies if args.family == 'C1' else dependencies['G1']


def read_dependency(paths, args, inputs, family):
    root = unit_directory(paths, args, family)
    completion = root / 'completion.json'
    if not completion.is_file():
        raise WaitingDependency(f'{family} completed unit required: ' + str(completion))
    result = read(completion)
    identity = read(root / 'identity.json')
    if result.get('status') != 'complete' or identity['inputs_signature'] != inputs['signature']:
        raise WaitingDependency(f'{family} completion/input fingerprint does not match this unit')
    for name, digest in identity['script_hashes'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise WaitingDependency(f'{family} source changed; recompute dependency before ' + args.family + ': ' + name)
    if sha(root / 'checkpoint.npz') != result['checkpoint_sha256']:
        raise RuntimeError(f'{family} checkpoint checksum mismatch')
    return dict(root=str(root), completion_sha256=sha(completion),
                selected=result['selected'], fingerprint=result['fingerprint'])


def validate_request(args):
    if args.family not in VALID_FAMILIES or not 0 <= args.outer_fold < 7 or args.unit_id < 0:
        raise ValueError('Invalid family/fold/unit ID')
    if (args.family.startswith('T') or args.family == 'C1') and args.tissue != 'leaf':
        raise ValueError('Transcriptome model requires leaf')
    targets = LEAF_TARGETS if args.tissue == 'leaf' else KERNEL_TARGETS
    if args.family == 'T11':
        if args.target != '__multitask_leaf__' or args.labels != 'L1':
            raise ValueError('T11 uses target=__multitask_leaf__ and L1, one joint five-target unit')
    elif args.target not in targets:
        raise ValueError('Target is outside protocol primary targets')
    if args.labels == 'L2' and (args.tissue != 'kernel' or args.target not in L2_TARGETS):
        raise ValueError('L2 is restricted to the three kernel fatty-acid targets')
    if args.debug_single_candidate and args.stage == 'full':
        raise ValueError('Debug single-candidate runs cannot use full stage')
    if args.debug_params and not args.debug_single_candidate:
        raise ValueError('--debug-params requires --debug-single-candidate')


class UnitFits:
    def __init__(self, data, args, paths, attempt, base_dependency, axes):
        self.data, self.args, self.paths, self.attempt = data, args, paths, Path(attempt)
        self.base_dependency, self.axes = base_dependency, axes
        self.prediction_cache = {}
        self.base_kernel_cache = {}
        self.special_scan_cache = {}
        self.model_fit_calls = 0
        self.cache_hits = 0
        self.sequence = 0
        self.inner = [self.get_fold(k) for k in range(6)]
        self.scopes = [FoldScope(f['train_rows'], f['eval_rows'], f['outer_test_rows'], k)
                       for k, f in enumerate(self.inner)]

    def get_fold(self, inner):
        if self.args.family == 'T11':
            return self.data.multitask_leaf_fold(self.args.scheme, self.args.outer_fold, inner)
        return self.data.fold(self.args.tissue, self.args.target, self.args.scheme, self.args.outer_fold,
                              self.args.labels, inner, genotype_extended=self.args.family.startswith('G') and self.args.tissue == 'leaf')

    def transformed(self, fold, params, seed):
        feature, model = split_params(params)
        kind = 'T' if self.args.family.startswith('T') else 'G'
        raw_train, raw_eval = self.data.features(fold, kind)
        builder = FeatureBuilder(kind, seed=seed,
            technical_hook=self.data.technical_hook(fold) if feature.get('technical') else None, **feature)
        result = builder.fit_transform(raw_train, raw_eval, fold['y_train'],
            fold['train_ids'], fold['eval_ids'], fold['outer_test_ids'])
        return result, builder, model, raw_train, raw_eval

    def batch_axis(self):
        if self.args.family in {'T1', 'G1_grid', 'G2', 'G3'}:
            return 'alpha', 'alphas'
        if self.args.family in {'T2', 'G4'}:
            return 'alpha_ratio', 'alpha_ratios'
        if self.args.family == 'T3':
            return 'n_components', 'components'
        return None, None

    def fit_regular_grid(self, fold, params, seed, use_cache):
        axis, batch_key = self.batch_axis()
        nonaxis = {k: v for k, v in params.items() if k != axis}
        key = canonical(plain(dict(scope=fold['inner_fold'], params=nonaxis)))
        requested = params.get(axis) if axis else None
        cache = self.prediction_cache.get(key) if use_cache else None
        token = canonical(plain(requested))
        if cache is not None and token in cache['predictions']:
            self.cache_hits += 1
            return cache['predictions'][token], cache['metadata'][token], None
        features, builder, model, raw_train, raw_eval = self.transformed(fold, params, seed)
        if axis:
            if use_cache:
                values = next(a.values for a in self.axes if a.name == axis)
                values = [v for v in values if cache is None or canonical(plain(v)) not in cache['predictions']]
            else:
                values = [params[axis]]
            model.pop(axis, None)
            model[batch_key] = values
        arguments = {}
        if self.args.family == 'G2':
            arguments = dict(raw_G_train=raw_train[:, builder.columns_], raw_G_eval=raw_eval[:, builder.columns_])
        fitted = fit_grid(self.args.family, model, features.train, fold['y_train'], features.eval,
                          rt=self.data.rt, **arguments)
        self.model_fit_calls += 1
        metadata = plain(dict(features=features.metadata, model=fitted['meta'],
                              converged=fitted['meta'].get('converged', True),
                              fit_seed=seed, batch_axis=axis, batch_candidate_count=len(fitted['predictions'])))
        if axis:
            current = cache or dict(predictions={}, metadata={})
            for candidate, prediction in zip(fitted['candidates'], fitted['predictions']):
                candidate_token = canonical(plain(candidate))
                current['predictions'][candidate_token] = np.asarray(prediction)
                current['metadata'][candidate_token] = metadata
            if use_cache:
                self.prediction_cache[key] = current
            # Preserve original requested float spelling; canonical matching must
            # not convert an integer PLS component to a float.
            if token not in current['predictions']:
                equivalent = [v for v in current['predictions'] if float(json.loads(v)) == float(requested)]
                if len(equivalent) != 1:
                    raise RuntimeError('Grid backend candidate identity mismatch')
                token = equivalent[0]
            return current['predictions'][token], current['metadata'][token], None
        prediction = fitted['predictions'][0]
        if use_cache:
            self.prediction_cache[key] = dict(predictions={token: prediction}, metadata={token: metadata})
        return prediction, metadata, None

    def base_kernel(self, fold, seed):
        key = fold['inner_fold']
        if key in self.base_kernel_cache:
            return self.base_kernel_cache[key]
        base_params = self.base_dependency['selected']['params']
        feature, model = split_params(base_params)
        raw_train, raw_eval = self.data.features(fold, 'G')
        builder = FeatureBuilder('G', seed=seed, **feature)
        feat = builder.fit_transform(raw_train, raw_eval, fold['y_train'], fold['train_ids'], fold['eval_ids'], fold['outer_test_ids'])
        K, C = self.data.cc.block_kernel(feat.train, feat.eval)
        result = fit_grid('G1', model, feat.train, fold['y_train'], feat.eval, rt=self.data.rt)
        cached = dict(K=K, C=C, alpha=float(result['alphas'][0]),
                      maf=float(feature.get('maf', .05)), feature=plain(feat.metadata),
                      reml=plain(result['meta'].get('reml')), dependency=self.base_dependency['fingerprint'])
        self.base_kernel_cache[key] = cached
        return cached

    def special(self, fold, params, seed, phase):
        from tuning_special import (SpecialCandidateUnavailable, fit_bglr, fit_g11, amp_sets, fit_amp)
        raw_train, raw_eval = self.data.features(fold, 'G')
        self.sequence += 1
        try:
            if self.args.family == 'G5':
                work = (self.paths['cache'] / 'bglr_units' / self.attempt.name / slug(self.args.target)
                        / f'{phase}_call{self.sequence:06d}_fold{fold["inner_fold"]}')
                result = fit_bglr(self.data.rt, raw_train, fold['y_train'], raw_eval,
                    train_ids=fold['train_ids'], eval_ids=fold['eval_ids'], outer_test_ids=fold['outer_test_ids'],
                    model=params['model'], R2=float(params['R2']), maf=.05,
                    seed=int(seed % (2 ** 31)), work_dir=work,
                    rscript=self.paths.get('rscript', 'Rscript'), r_library=self.paths.get('r_library'))
            else:
                base = self.base_kernel(fold, seed)
                common = dict(train_ids=fold['train_ids'], eval_ids=fold['eval_ids'],
                              outer_test_ids=fold['outer_test_ids'], alpha=base['alpha'], maf=base['maf'])
                if self.args.family == 'G11':
                    result = fit_g11(self.data.rt, raw_train, fold['y_train'], raw_eval,
                        base['K'], base['C'], self.data.chrom_pos[:, 0], self.data.chrom_pos[:, 1],
                        threshold=float(params['threshold']), top=int(params['top']),
                        window_bp=int(params['window_bp']), cache=self.special_scan_cache, **common)
                else:
                    marker_set = amp_sets(self.data.rt, self.data.chrom_pos[:, 0], self.data.chrom_pos[:, 1],
                        self.args.target, threshold=float(params['threshold']), window_bp=int(params['window_bp']))
                    result = fit_amp(self.data.rt, raw_train, fold['y_train'], raw_eval,
                        base['K'], base['C'], marker_set['marker_indices'], weight=float(params['weight']), **common)
                    result['metadata']['amp_set'] = marker_set['metadata']
                result['metadata']['base_G1'] = {k: v for k, v in base.items() if k not in ('K', 'C')}
        except SpecialCandidateUnavailable as exc:
            raise CandidateUnavailable(str(exc)) from exc
        self.model_fit_calls += 1
        metadata = plain(dict(result.get('metadata', {}), edge_unresolved=result.get('edge_unresolved', False),
                              converged=result.get('converged', True)))
        return np.asarray(result['prediction']), metadata, result.get('best_iteration')

    def fit(self, fold, params, seed, *, use_cache=False, refit_iterations=None, phase='inner'):
        # Outer model entry points receive X_eval but never y_eval.
        if self.args.family == 'C1':
            return self.combined_kernel(fold, params, seed, use_cache)
        if self.args.family in GRID_BACKENDS:
            return self.fit_regular_grid(fold, params, seed, use_cache)
        if self.args.family in SPECIAL:
            return self.special(fold, params, seed, phase)
        from tuning_estimators import fit_predict
        feature, builder, model, _, _ = self.transformed(fold, params, seed)
        outer = fold['inner_fold'] is None
        fitted = fit_predict(self.args.family, model, feature.train, fold['y_train'], feature.eval,
                            y_eval=None if outer else fold['y_eval'], seed=seed,
                            refit_iterations=refit_iterations if outer else None)
        self.model_fit_calls += 1
        metadata = plain(dict(features=feature.metadata, model=fitted['metadata'],
                              edge_unresolved=fitted['edge_unresolved'],
                              converged=fitted.get('converged', True)))
        return fitted['prediction'], metadata, fitted['best_iteration']

    def combined_kernel(self, fold, params, seed, use_cache):
        from tuning_combine import fit_c1
        key = canonical(dict(scope=fold['inner_fold'], weight=params['weight']))
        token = canonical(params['alpha'])
        cached = self.prediction_cache.get(key) if use_cache else None
        if cached and token in cached['predictions']:
            self.cache_hits += 1
            return cached['predictions'][token], cached['metadata'], None
        transformed, feature_audits = {}, {}
        for kind, family in (('T', 'T1'), ('G', 'G1')):
            feature, _ = split_params(self.base_dependency[family]['selected']['params'])
            raw_train, raw_eval = self.data.features(fold, kind)
            builder = FeatureBuilder(kind, seed=seed,
                technical_hook=self.data.technical_hook(fold) if feature.get('technical') else None, **feature)
            transformed[kind] = builder.fit_transform(raw_train, raw_eval, fold['y_train'],
                fold['train_ids'], fold['eval_ids'], fold['outer_test_ids'])
            feature_audits[kind] = transformed[kind].metadata
        alphas = (next(a.values for a in self.axes if a.name == 'alpha') if use_cache else [params['alpha']])
        if cached:
            alphas = [a for a in alphas if canonical(a) not in cached['predictions']]
        fit = fit_c1(self.data.rt, transformed['T'].train, transformed['T'].eval,
                     transformed['G'].train, transformed['G'].eval, fold['y_train'],
                     weight=float(params['weight']), alphas=alphas)
        self.model_fit_calls += 1
        metadata = plain(dict(features=feature_audits, model=fit['metadata'],
            dependencies={k: v['fingerprint'] for k, v in self.base_dependency.items()},
            feature_selection_source=dict(T='T1', G='G1'),
            training_scope='common_core_only; G1-selected feature parameters refitted on this scope',
            fit_seed=seed, converged=True))
        predictions = {} if cached is None else cached['predictions']
        predictions.update({canonical(a): np.asarray(p) for a, p in zip(alphas, fit['predictions'])})
        if use_cache:
            self.prediction_cache[key] = dict(predictions=predictions, metadata=metadata)
        return predictions[token], metadata, None

    def callback(self, params, scope, seed, cap, patience):
        if cap is not None or patience is not None:
            raise AssertionError('Family backends own A1; engine must not apply another cap')
        fold = self.inner[scope.index]
        if not np.array_equal(fold['train_rows'], scope.train) or not np.array_equal(fold['eval_rows'], scope.validation):
            raise AssertionError('Inner fit scope changed')
        pred, metadata, iterations = self.fit(fold, params, seed, use_cache=self.args.family in GRID_FAMILIES,
                                             phase='tuning')
        return FoldResult(fold['y_train'], fold['y_eval'], pred, fold['train_rows'],
                          fold['train_rows'], iterations, metadata)

    def replay_and_refit(self, params, trial_id, refit_iterations, outer, label):
        core = outer['core_train_rows']
        shape = (len(core),) + outer['y_train'].shape[1:]
        oof, truth = np.full(shape, np.nan), np.full(shape, np.nan)
        seen = np.zeros(len(core), dtype=int)
        positions = {int(row): j for j, row in enumerate(core)}
        details = []
        for k, fold in enumerate(self.inner):
            seed = (20261028 + self.args.unit_id + trial_id * 1009 + k * 9176) % (2 ** 32)
            pred, meta, iterations = self.fit(fold, params, seed, use_cache=False, phase=label + '_inner_refit')
            where = np.asarray([positions[int(row)] for row in fold['eval_rows']], dtype=int)
            oof[where], truth[where] = pred, fold['y_eval']
            seen[where] += 1
            result = FoldResult(fold['y_train'], fold['y_eval'], pred, fold['train_rows'], fold['train_rows'], iterations, meta)
            loss = normalized_mse(result, self.scopes[k])[0]
            details.append(dict(fold=k, seed=seed, inner_loss=loss, best_iteration=iterations, metadata=meta))
        if not np.all(seen == 1) or not np.isfinite(oof).all():
            raise AssertionError('Selected inner OOF predictions do not cover core training rows exactly once')
        seed = (20261028 + self.args.unit_id + trial_id * 1009 + 6 * 9176) % (2 ** 32)
        pred, meta, iterations = self.fit(outer, params, seed, use_cache=False,
            refit_iterations=refit_iterations, phase=label + '_outer_refit')
        return dict(pred=np.asarray(pred), oof=oof, oof_y_eval=truth, inner_details=details,
                    outer_metadata=meta, outer_seed=seed, outer_best_iteration=iterations)


def chosen_record(result, params):
    matches = [r for r in result['records'] if r['state'] == 'COMPLETE' and canonical(r['params']) == canonical(params)]
    if not matches:
        raise RuntimeError('Selected parameter configuration lacks a complete trial')
    return min(matches, key=lambda r: (r['mean_inner_loss'], r['trial_id']))


def iteration_median(record):
    values = [v for v in record['n_iter_best'] if v is not None]
    return max(1, int(np.rint(np.median(values)))) if values else None


def execute(paths, args):
    validate_request(args)
    gates = gate_check(paths, args.stage)
    if args.check_only:
        config = dict(status='configuration_checked_only', arguments=vars(args), paths=paths,
                      gates=gates, no_models_fitted=True)
        print(json.dumps(plain(config), ensure_ascii=True, indent=2))
        return config
    if args.family == 'G13' or (args.family == 'G12' and (args.tissue != 'kernel' or args.target not in ('Linoleic acid', 'log2(Oleic/Linoleic)'))):
        root = unit_directory(paths, args)
        record = dict(status='not_evaluated', family=args.family,
                      reason='PlantCaduceus table is absent; no score/coverage input configured' if args.family == 'G13' else 'G12 applies only to kernel linoleic acid and O/L',
                      no_predictions_generated=True)
        if args.family == 'G13' and paths.get('plantcaduceus') and Path(paths['plantcaduceus']).exists():
            raise WaitingDependency('G13 annotation table present: coverage verification and weighted-kernel adapter are required')
        target = root / 'not_evaluated.json'
        if not target.exists():
            write_new(target, record)
        return record
    inputs = verify_inputs(paths)
    scripts = source_hashes(args.family)
    base = dependency(paths, args, inputs)
    config = dict(tissue=args.tissue, target=args.target, scheme=args.scheme, outer_fold=args.outer_fold,
                  family=args.family, labels=args.labels, unit_id=args.unit_id, stage=args.stage,
                  debug_single_candidate=args.debug_single_candidate, debug_params=args.debug_params)
    identity = dict(config=config, inputs_signature=inputs['signature'], script_hashes=scripts,
                    environment=environment_versions(), base_dependency=base,
                    gates=gates, protocol_sha256=sha(paths['data'] / 'meta/step12/protocol_step12.json'))
    identity['fingerprint'] = fingerprint(identity)
    root = unit_directory(paths, args)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'identity.json').exists():
        prior = read(root / 'identity.json')
        if prior['fingerprint'] != identity['fingerprint']:
            raise RuntimeError('Existing unit fingerprint differs; use a new output root, never overwrite/reuse mismatched results')
    else:
        write_new(root / 'identity.json', identity)
    if (root / 'completion.json').is_file():
        completed = read(root / 'completion.json')
        if completed['fingerprint'] != identity['fingerprint'] or sha(root / 'checkpoint.npz') != completed['checkpoint_sha256']:
            raise RuntimeError('Completed checkpoint fingerprint/checksum mismatch')
        return dict(status='reused', completion=str(root / 'completion.json'), fingerprint=identity['fingerprint'])
    claim = root / '.active.lock'
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), fingerprint=identity['fingerprint'])).encode())
    os.close(fd)
    started = time.perf_counter()
    cpu_started = cpu_clock()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + f'_{os.getpid()}'
    attempt = root / 'attempts' / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        data = step12Data(paths['project'], paths['data'], paths['design'], paths['cache'])
        # Obtain scopes before defining component range; outer labels are not loaded yet.
        inner_sizes = [len(data.multitask_leaf_fold(args.scheme, args.outer_fold, k)['train_rows'])
                       if args.family == 'T11' else len(data.fold(args.tissue, args.target, args.scheme,
                            args.outer_fold, args.labels, k, genotype_extended=args.family.startswith('G') and args.tissue == 'leaf')['train_rows'])
                       for k in range(6)]
        axes, fixed = grid_spec(args.family, max_components=min(inner_sizes) - 1) if args.family in GRID_FAMILIES else ([], {})
        fitter = UnitFits(data, args, paths, attempt, base, axes)
        unit = Unit(args.tissue, args.target, args.scheme, args.outer_fold, args.family, args.unit_id)
        engine = TuningEngine(unit, fitter.scopes, fitter.callback, simplicity_key=simplicity,
                              record_callback=RecordSink(attempt / 'trials'))
        if args.debug_single_candidate:
            params = dict(fixed, **{axis.name: axis.values[0] for axis in axes})
            if not axes:
                dims = optuna_spec(args.family)
                params = {name: (dim.choices[0] if dim.kind == 'categorical' else
                                 int(dim.low) if dim.kind == 'int' else float(dim.low)) for name, dim in dims.items()}
            if args.debug_params:
                params.update(json.loads(args.debug_params))
            # Debug intentionally evaluates exactly one candidate, no pruning or expansion.
            for axis in axes:
                axis.values = [params[axis.name]]
            engine.evaluate(params, 0)
            result = engine.select(edges={}, extensions=[], stop_reason='DEBUG_SINGLE_CANDIDATE_NOT_COMPLETE_PILOT',
                                   search_metadata=dict(debug_only=True, complete_protocol_budget=False))
            result['selected']['converged'] = False
        elif args.family in GRID_FAMILIES:
            result = engine.grid(axes, fixed=fixed)
        else:
            result = engine.optuna(optuna_spec(args.family))
        selected = result['selected']
        best = chosen_record(result, selected['params'])
        one_params = selected['one_se_params']
        if one_params is None:
            raise RuntimeError('Protocol requires one-SE sensitivity selection')
        sensitive = chosen_record(result, one_params)
        # Outer labels/features become available only after parameter selection.
        outer = fitter.get_fold(None)
        main = fitter.replay_and_refit(selected['params'], best['trial_id'], iteration_median(best), outer, 'selected')
        one = fitter.replay_and_refit(one_params, sensitive['trial_id'], iteration_median(sensitive), outer, 'one_se')
        inner_delta = max(abs(a['inner_loss'] - b) for a, b in zip(main['inner_details'], best['inner_losses']))
        if inner_delta > 1e-7:
            raise AssertionError(f'Selected replay differs from original six-fold loss by {inner_delta}; seeds/state changed')
        def evaluation_r2(pred, truth):
            observed = np.isfinite(truth)
            pred, truth = pred[observed], truth[observed]
            denominator = np.sum((truth - truth.mean()) ** 2)
            return float(1 - np.sum((pred - truth) ** 2) / denominator) if denominator > 0 else None
        selected['outer_R2'] = (evaluation_r2(main['pred'], outer['y_eval']) if outer['y_eval'].ndim == 1 else
            {target: evaluation_r2(main['pred'][:, j], outer['y_eval'][:, j]) for j, target in enumerate(LEAF_TARGETS)})
        selected['tuning_budget_complete'] = not args.debug_single_candidate
        selected['one_se_independent_refit'] = True
        selected['one_se_simplicity_rule'] = simplicity.__doc__.strip()
        selected['replay_maximum_inner_loss_difference'] = inner_delta
        selected['model_fit_converged'] = all(d['metadata'].get('converged', True) for d in main['inner_details']) and main['outer_metadata'].get('converged', True)
        selected['converged'] &= selected['model_fit_converged']
        write_tuning_outputs(attempt, result)
        write_new(attempt / 'selected_refit.json', {k: v for k, v in main.items() if k not in ('pred', 'oof', 'oof_y_eval')})
        write_new(attempt / 'one_se_refit.json', {k: v for k, v in one.items() if k not in ('pred', 'oof', 'oof_y_eval')})
        write_new(attempt / 'data_and_fit_audit.json', data.manifest())
        if source_hashes(args.family) != scripts:
            raise RuntimeError('Source changed during the unit; refusing to certify checkpoint')
        core_positions = {int(row): i for i, row in enumerate(outer['train_rows'])}
        core_y = outer['y_train'][[core_positions[int(row)] for row in outer['core_train_rows']]]
        checkpoint = root / 'checkpoint.npz'
        core_index = {int(row): j for j, row in enumerate(outer['core_train_rows'])}
        inner_assignment = np.full(len(core_index), -1, dtype=int)
        for fold in fitter.inner:
            inner_assignment[[core_index[int(row)] for row in fold['eval_rows']]] = fold['inner_fold']
        assert np.all(inner_assignment >= 0), 'Missing core OOF fold assignment'
        with checkpoint.open('xb') as handle:
            np.savez_compressed(handle, eval_rows=outer['eval_rows'], pred=main['pred'], y_eval=outer['y_eval'],
                eval_ids=np.asarray(outer['eval_ids'], dtype=str), core_train_rows=outer['core_train_rows'],
                core_train_ids=np.asarray(data.ids[args.tissue][outer['core_train_rows']], dtype=str),
                inner_fold_index=inner_assignment, oof=main['oof'],
                oof_y_eval=main['oof_y_eval'], coretrain_y_outer=core_y, train_rows=outer['train_rows'],
                targets=np.asarray(LEAF_TARGETS if args.family == 'T11' else [args.target], dtype=str),
                one_se_pred=one['pred'], one_se_oof=one['oof'], one_se_oof_y_eval=one['oof_y_eval'],
                fingerprint=np.asarray(identity['fingerprint']), selected_params_json=np.asarray(canonical(selected['params'])),
                one_se_params_json=np.asarray(canonical(one_params)))
        completion = dict(status='complete', fingerprint=identity['fingerprint'], unit=config, selected=selected,
            checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), attempt=str(attempt),
            inputs_signature=inputs['signature'], script_hashes=scripts, stage=args.stage,
            counts_as_full_pilot=not args.debug_single_candidate and args.stage == 'pilot',
            tuning_budget_complete=not args.debug_single_candidate, model_fit_calls=fitter.model_fit_calls,
            grid_prediction_cache_hits=fitter.cache_hits, seconds_total=time.perf_counter() - started,
            cpu_seconds_total=None if cpu_started is None else cpu_clock() - cpu_started,
            cpu_measurement='process_time + completed-child user/system CPU (resource.RUSAGE_CHILDREN)' if cpu_started is not None else
                            'unavailable on Windows; wall seconds retained; do not interpret walltime as core-hours',
            checkpoint_storage='small prediction-only NPZ stored beside unit metadata under OUT12; large matrices/cache remain EXT12',
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            outer_test_labels_used_for_selection=False, one_se_independent_refit=True,
            full_run_gate_check=gates)
        write_new(root / 'completion.json', completion)
        return completion
    except Exception as exc:
        write_new(attempt / 'failure.json', dict(error=type(exc).__name__, message=str(exc),
                  fingerprint=identity['fingerprint'], no_complete_checkpoint=True,
                  seconds=time.perf_counter() - started))
        raise
    finally:
        # This process created the exact claim file; release only its own lock.
        if claim.is_file() and read(claim).get('pid') == os.getpid():
            claim.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--tissue', choices=('leaf', 'kernel'), required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--scheme', choices=('random', 'genetic'), required=True)
    parser.add_argument('--outer-fold', type=int, required=True)
    parser.add_argument('--family', required=True)
    parser.add_argument('--labels', choices=('L1', 'L2'), default='L1')
    parser.add_argument('--unit-id', type=int, required=True)
    parser.add_argument('--stage', choices=('pilot', 'full'), required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--debug-single-candidate', action='store_true')
    parser.add_argument('--debug-params', help='JSON overrides, only for explicit debug single candidate')
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            result = execute(load_paths(args.paths), args)
    except WaitingDependency as exc:
        print(json.dumps(dict(status='waiting_dependency', reason=str(exc)), ensure_ascii=True))
        return 3
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=type(exc).__name__, reason=str(exc)), ensure_ascii=True))
        raise
    if not args.check_only:
        compact = {k: result[k] for k in ('status', 'fingerprint', 'checkpoint', 'checkpoint_sha256',
                   'seconds_total', 'counts_as_full_pilot', 'model_fit_calls', 'grid_prediction_cache_hits', 'reason') if k in result}
        print(json.dumps(plain(compact), ensure_ascii=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
