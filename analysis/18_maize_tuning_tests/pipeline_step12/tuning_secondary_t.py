"""Independent historical T6--T10 configuration/budget controls on step12 folds.

This module is outside the primary bundle. It reuses historical estimator math
but refits expression QC/scaling/PCA and L1 labels separately on each actual
inner training set. Historical runners shared outer-training preprocessing and
outer-L1 labels across inner splits. These controls are therefore explicitly
named *_oldbudget_foldlocal, not exact reproductions of historical predictions.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import types
import warnings

import numpy as np
from threadpoolctl import threadpool_limits
from tuning_data import LEAF_TARGETS, assert_disjoint, row_hash

FAMILIES = {'T6': 'TR3_lightgbm', 'T7': 'TR4_xgboost', 'T8': 'TR1_random_forest',
            'T9': 'TR2_extra_trees', 'T10': 'NN1_mlp_single'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _frozen(rt):
    if hasattr(rt, '_tuning_secondary_t_frozen'):
        return rt._tuning_secondary_t_frozen
    tree_path = rt.project/'reports/step4_20261009/trees/scripts/trees_core.py'
    nn_path = rt.project/'reports/step4_20261009/neural/scripts/nn_track.py'
    tree_names = ['FOREST_N_TREES', 'FOREST_MAX_FEATURES', 'FOREST_MIN_LEAF', 'FOREST_GRID',
                  'GBM_TRIALS', 'GBM_MAX_ROUNDS', 'GBM_EARLY_STOP', 'TIE_RTOL', '_mse',
                  'round_half_up', '_lgb_suggest', '_lgb_fixed', '_xgb_suggest', '_xgb_fixed', '_LGB', '_XGB']
    trees = rt.extract('secondary_r4_trees', tree_path, tree_names, dict(time=time))
    neural = rt.extract('secondary_r4_neural', nn_path,
        ['HIDDEN', 'INPUTS', 'N_INPUT', 'N_TRIALS', 'N_SEEDS', 'N_PCA', 'N_VAR', 'MLP_FIXED',
         'FAIL_LOSS', 'n_weights', 'fit_predict', 'select'], dict(time=time, warnings=warnings))
    transform = rt.extract('secondary_r4_T_transform', rt.project/'modeling.py', ['FeatureTransform'])
    # Reuse unchanged estimator-construction, fit and prediction nodes from the
    # historical run_forest. Only its grid/fold orchestration is replaced.
    source = Path(rt.observe(tree_path)).read_text(encoding='utf-8-sig')
    original = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'run_forest')
    body = []
    for node in original.body:
        if isinstance(node, ast.ImportFrom) and node.module == 'sklearn.ensemble':
            body.append(copy.deepcopy(node))
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('est', 'm') for t in node.targets):
            body.append(copy.deepcopy(node))
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'fit'
              and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == 'm'):
            body.append(copy.deepcopy(node))
    result = next(node for node in original.body if isinstance(node, ast.Return)).value
    predict = next(kw.value for kw in result.keywords if kw.arg == 'pred_test')
    if len(body) != 4:
        raise AssertionError('Historical forest AST layout changed')
    body.append(ast.Return(value=copy.deepcopy(predict)))
    function = ast.parse('def fit_forest(kind, Xtr, ytr, Xte, seed, n_jobs, mf, msl):\n    pass\n').body[0]
    function.body = body
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = dict(FOREST_N_TREES=trees.FOREST_N_TREES)
    exec(compile(module, str(tree_path), 'exec'), scope)
    rt.sources['secondary_r4_forest_estimator'] = dict(path=str(tree_path), sha256=_sha(tree_path),
        definitions=['run_forest estimator constructor, fit, predict nodes'],
        extracted_ast_sha256=hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest(),
        method='unchanged original constructor/fit/predict AST nodes; separate fold orchestration')
    value = types.SimpleNamespace(trees=trees, neural=neural, transform=transform, fit_forest=scope['fit_forest'])
    rt._tuning_secondary_t_frozen = value
    return value


def _prepared(data, fold, family, frozen):
    """Fit historical expression transforms exclusively on this fold's train."""
    assert_disjoint(fold['train_rows'], fold['eval_rows'], fold['outer_test_rows'],
                    inner=fold['inner_fold'] is not None)
    raw, evaluation = data.features(fold, 'T')
    ft = frozen.transform.FeatureTransform('T').fit(raw)
    train, valid = ft.transform(raw), ft.transform(evaluation)
    positions = np.flatnonzero(ft.keep)
    ranking = np.argsort(-ft.scale[positions]**2, kind='stable')
    if family != 'T10':
        selected = ranking[:3000]
        matrices = {'var3000': (train[:, selected], valid[:, selected])}
        chosen = positions[selected]
        pca_info = None
    else:
        from sklearn.decomposition import PCA
        needed = frozen.neural.N_PCA
        if min(len(train)-1, train.shape[1]) < needed:
            raise ValueError('Historical PCA128 control requires sufficient inner-training rank')
        pca = PCA(n_components=needed, svd_solver='full').fit(train)
        score_train, score_eval = pca.transform(train), pca.transform(valid)
        mean, scale = score_train.mean(0), score_train.std(0)
        if not np.all(scale > 1e-12):
            raise ValueError('Historical PCA control has a degenerate component')
        score_train, score_eval = (score_train-mean)/scale, (score_eval-mean)/scale
        matrices = {name: (score_train[:, :frozen.neural.N_INPUT[name]], score_eval[:, :frozen.neural.N_INPUT[name]])
                    for name in frozen.neural.INPUTS if name.startswith('pca')}
        selected = ranking[:frozen.neural.N_VAR]
        matrices['var2000'] = train[:, selected], valid[:, selected]
        chosen = positions[selected]
        pca_info = dict(n_components=needed, score_scaling='training score mean and population SD',
                        explained_variance_ratio=pca.explained_variance_ratio_.tolist())
    if not all(np.isfinite(array).all() for pair in matrices.values() for array in pair):
        raise FloatingPointError('Secondary T preprocessing generated nonfinite features')
    metadata = dict(inner_fold=fold['inner_fold'], training_rows=fold['train_rows'].tolist(),
        validation_rows=fold['eval_rows'].tolist(), outer_test_rows=fold['outer_test_rows'].tolist(),
        training_ids=np.asarray(fold['train_ids'], str).tolist(),
        training_rows_sha256=row_hash(fold['train_rows']), n_quality_pass=int(ft.keep.sum()),
        selected_variance_columns=chosen.tolist(), pca=pca_info,
        fit_excludes_current_evaluation=True, fit_excludes_outer_test=True,
        transformation='fixed FeatureTransform T, 50% expression filter, training variance/scaling; optional training PCA and score scaling')
    return matrices, metadata


def _fit(family, frozen, X, y, evaluation, params, seed, *, y_eval=None, refit_iterations=None):
    """One real historical estimator fit. Outer evaluation labels are forbidden."""
    if y_eval is not None and refit_iterations is not None:
        raise ValueError('Outer refit iterations cannot be combined with evaluation labels')
    if family in ('T8', 'T9'):
        if y_eval is not None:
            raise ValueError('Forest fitting does not accept evaluation labels')
        prediction = frozen.fit_forest('rf' if family == 'T8' else 'et', X, y, evaluation,
            int(seed), 1, float(params['max_features']), int(params['min_samples_leaf']))
        return prediction, None, dict(n_estimators=500, converged=True, evaluation_labels_received=False)
    if family in ('T6', 'T7'):
        runner_type = frozen.trees._LGB if family == 'T6' else frozen.trees._XGB
        if y_eval is not None:
            # The historical low-level method slices this concatenation into
            # separate training and early-stopping datasets; transforms were
            # already fitted on X only. Evaluation labels are used only here.
            tr, va = np.arange(len(X)), np.arange(len(X), len(X)+len(evaluation))
            runner = runner_type(np.vstack([X, evaluation]), np.r_[y, y_eval], [(tr, va)], int(seed), 1)
            prediction, iterations = runner.fit_inner(params, 0)
            return prediction, iterations, dict(converged=True, evaluation_labels_received=True,
                early_stopping_scope='current inner validation', patience=50, maximum_iterations=3000)
        if refit_iterations is None or int(refit_iterations) < 1:
            raise ValueError('Historical GBM outer fit requires inner-derived iteration count')
        runner = runner_type(X, y, [], int(seed), 1)
        prediction, _ = runner.fit_full(params, int(refit_iterations), evaluation)
        return prediction, int(refit_iterations), dict(converged=True, evaluation_labels_received=False,
                                                     n_estimators=int(refit_iterations))
    if family != 'T10' or y_eval is not None:
        raise ValueError('Unsupported secondary family or unexpected MLP evaluation labels')
    prediction, info = frozen.neural.fit_predict(X, y, [evaluation], params['hidden'],
                                                params['alpha'], params['learning_rate_init'], int(seed))
    return prediction[0][:, 0], info['n_iter'], dict(info, evaluation_labels_received=False,
        early_stopping_scope='historical MLP internal 15% split of current training rows only')


def _inner_truth(folds, core):
    positions = {int(row): i for i, row in enumerate(core)}
    truth, seen, locations = np.full(len(core), np.nan), np.zeros(len(core), int), []
    for fold in folds:
        where = np.asarray([positions[int(row)] for row in fold['eval_rows']], int)
        truth[where] = fold['y_eval']
        seen[where] += 1
        locations.append(where)
    if not np.all(seen == 1) or not np.isfinite(truth).all():
        raise AssertionError('Secondary inner evaluation rows do not cover core exactly once')
    return truth, locations


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_secondary_t(data, tissue, target, scheme, outer_fold, family, unit_id):
    """Return one full-budget L1 historical-configuration control checkpoint.

    No files are written, no main gate is certified, and no outer performance is
    used for selection. The caller must persist this under a secondary namespace.
    """
    if tissue != 'leaf' or target not in LEAF_TARGETS or scheme not in ('random', 'genetic'):
        raise ValueError('Secondary T controls require a protocol leaf target/scheme')
    if (family not in FAMILIES or isinstance(outer_fold, bool) or int(outer_fold) != outer_fold
            or not 0 <= outer_fold < 7 or isinstance(unit_id, bool) or int(unit_id) != unit_id or unit_id < 0):
        raise ValueError('Invalid secondary family, outer fold or stable unit ID')
    started, cpu_start = time.perf_counter(), time.process_time()
    base_seed = int((20261028+unit_id) % (2**32-1))
    tune_seed = int((base_seed+outer_fold) % (2**32-1))
    frozen = _frozen(data.rt)
    folds = [data.fold(tissue, target, scheme, outer_fold, 'L1', k) for k in range(6)]
    core = np.unique(np.concatenate([fold['eval_rows'] for fold in folds]))
    for fold in folds:
        assert_disjoint(fold['train_rows'], fold['eval_rows'], fold['outer_test_rows'], inner=True)
        if not np.array_equal(np.union1d(fold['train_rows'], fold['eval_rows']), core):
            raise AssertionError('Secondary inner fold does not partition the common core')
    truth, positions = _inner_truth(folds, core)
    records, prediction_cache, fit_audits, feature_audits = [], {}, [], []
    prepared = []
    with threadpool_limits(limits=1):
        for fold in folds:
            matrices, audit = _prepared(data, fold, family, frozen)
            prepared.append(matrices)
            feature_audits.append(audit)

        def evaluate(params, trial_number):
            oof, iterations, details, fold_losses = np.full(len(core), np.nan), [], [], []
            for k, fold in enumerate(folds):
                choice = params['input'] if family == 'T10' else 'var3000'
                X, evaluation = prepared[k][choice]
                prediction, iteration, detail = _fit(family, frozen, X, fold['y_train'], evaluation,
                    params, tune_seed if family == 'T10' else base_seed,
                    y_eval=fold['y_eval'] if family in ('T6', 'T7') else None)
                prediction = np.asarray(prediction, float)
                if prediction.shape != fold['y_eval'].shape:
                    raise AssertionError('Secondary inner prediction shape differs')
                if not np.isfinite(prediction).all() and family != 'T10':
                    raise FloatingPointError('Historical tree returned nonfinite predictions')
                oof[positions[k]] = prediction
                iterations.append(iteration)
                details.append(detail)
                fold_losses.append(float(np.mean((prediction-fold['y_eval'])**2)))
                fit_audits.append(dict(trial=int(trial_number), inner_fold=k, stage='inner',
                    training_rows=fold['train_rows'].tolist(), evaluation_rows=fold['eval_rows'].tolist(),
                    outer_test_rows=fold['outer_test_rows'].tolist(),
                    training_rows_sha256=row_hash(fold['train_rows']),
                    fit_excludes_current_evaluation=True, fit_excludes_outer_test=True,
                    evaluation_labels_received=family in ('T6', 'T7'),
                    evaluation_labels_role='inner early stopping only' if family in ('T6', 'T7') else 'none',
                    seed=tune_seed if family == 'T10' else base_seed))
            failed = not np.isfinite(oof).all() or any(bool(item.get('failed')) for item in details)
            loss = frozen.neural.FAIL_LOSS if failed else frozen.trees._mse(truth, oof)
            record = dict(trial=int(trial_number), params=dict(params), inner_mse=float(loss),
                inner_loss_per_fold=fold_losses, failed=int(failed), n_iter=iterations, fit_details=details,
                seed=tune_seed if family == 'T10' else base_seed)
            if family == 'T10':
                record.update(params)
            records.append(record)
            prediction_cache[int(trial_number)] = oof
            return loss

        if family in ('T8', 'T9'):
            for trial, (features, leaf) in enumerate(frozen.trees.FOREST_GRID):
                evaluate(dict(max_features=features, min_samples_leaf=leaf), trial)
            best_loss = min(record['inner_mse'] for record in records)
            selected = next(record for record in records
                            if record['inner_mse'] <= best_loss*(1+frozen.trees.TIE_RTOL))
            budget, sampler = 16, None
        else:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            sampler = optuna.samplers.TPESampler(seed=tune_seed)
            study = optuna.create_study(direction='minimize', sampler=sampler)

            def objective(trial):
                if family == 'T10':
                    params = dict(input=trial.suggest_categorical('input', list(frozen.neural.INPUTS)),
                        hidden=trial.suggest_categorical('hidden', list(frozen.neural.HIDDEN)),
                        alpha=trial.suggest_float('alpha', 1e-4, 10., log=True),
                        learning_rate_init=trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True))
                else:
                    params = (frozen.trees._lgb_suggest if family == 'T6' else frozen.trees._xgb_suggest)(trial)
                return evaluate(params, trial.number)

            budget = frozen.neural.N_TRIALS if family == 'T10' else frozen.trees.GBM_TRIALS
            study.optimize(objective, n_trials=budget)
            if family == 'T10':
                selected, tied = frozen.neural.select(records)
            else:
                best_loss = min(record['inner_mse'] for record in records)
                selected = next(record for record in records
                                if record['inner_mse'] <= best_loss*(1+frozen.trees.TIE_RTOL))
            sampler = dict(class_name=type(sampler).__name__, seed=tune_seed,
                           n_startup_trials=getattr(sampler, '_n_startup_trials', None),
                           multivariate=getattr(sampler, '_multivariate', None))
        if len(records) != budget or selected['failed'] or not np.isfinite(prediction_cache[selected['trial']]).all():
            raise RuntimeError('Historical-budget control lacks a complete usable selected configuration')

        # Load the outer fold only after all parameter-selection decisions.
        outer = data.fold(tissue, target, scheme, outer_fold, 'L1')
        if not np.array_equal(outer['core_train_rows'], core) or not np.array_equal(outer['train_rows'], core):
            raise AssertionError('Outer core rows differ from selected inner coverage')
        matrices, audit = _prepared(data, outer, family, frozen)
        feature_audits.append(audit)
        params = selected['params']
        choice = params['input'] if family == 'T10' else 'var3000'
        X, evaluation = matrices[choice]
        refit_iterations = (max(1, frozen.trees.round_half_up(1.1*np.mean(selected['n_iter'])))
                            if family in ('T6', 'T7') else None)
        seeds = [int((tune_seed+1000*j) % (2**32-1)) for j in range(5)] if family == 'T10' else [base_seed]
        outer_predictions, outer_details = [], []
        for seed in seeds:
            prediction, iteration, detail = _fit(family, frozen, X, outer['y_train'], evaluation,
                                                params, seed, refit_iterations=refit_iterations)
            prediction = np.asarray(prediction, float)
            if prediction.shape != outer['y_eval'].shape:
                raise AssertionError('Secondary outer prediction shape differs')
            outer_predictions.append(prediction)
            outer_details.append(detail)
            fit_audits.append(dict(trial=selected['trial'], inner_fold=None, stage='outer', seed=seed,
                training_rows=outer['train_rows'].tolist(), evaluation_rows=outer['eval_rows'].tolist(),
                outer_test_rows=outer['outer_test_rows'].tolist(),
                training_rows_sha256=row_hash(outer['train_rows']), fit_excludes_current_evaluation=True,
                fit_excludes_outer_test=True, evaluation_labels_received=False, evaluation_labels_role='none'))
        outer_predictions = np.asarray(outer_predictions)
        valid_seeds = np.isfinite(outer_predictions).all(1)
        if not valid_seeds.any():
            raise FloatingPointError('Every historical outer refit failed')
        prediction = outer_predictions[valid_seeds].mean(0)

    inner_fold_index = np.full(len(core), -1, dtype=int)
    for k, where in enumerate(positions):
        inner_fold_index[where] = k
    return dict(tissue=tissue, target=target, scheme=scheme, outer_fold=int(outer_fold), family=family,
        model=family+'_oldbudget_foldlocal', label='L1', eval_rows=outer['eval_rows'].copy(),
        eval_ids=np.asarray(outer['eval_ids'], dtype=str), pred=prediction, y_eval=outer['y_eval'].copy(),
        core_train_rows=core, core_train_ids=np.asarray(outer['train_ids'], dtype=str),
        oof=prediction_cache[selected['trial']], oof_y_eval=truth, train_rows=outer['train_rows'].copy(),
        coretrain_y_outer=outer['y_train'].copy(), inner_fold_index=inner_fold_index,
        targets=np.asarray([target], dtype=str), outer_seed_predictions=outer_predictions,
        selections=dict(params=params, selected_trial=selected['trial'], mean_inner_mse=selected['inner_mse'],
            inner_loss_per_fold=selected['inner_loss_per_fold'], n_trials=len(records),
            full_historical_budget=True, trials=records, sampler=sampler, refit_iterations=refit_iterations,
            refit_seeds=seeds, n_refit_ok=int(valid_seeds.sum()), outer_fit_details=outer_details,
            model_fit_calls=len(fit_audits), outer_test_labels_used_for_selection=False),
        audit=dict(feature_scopes=feature_audits, model_fit_scopes=fit_audits,
            label_scopes=[copy.deepcopy(fold.get('audit', {})) for fold in [*folds, outer]],
            historical_family=FAMILIES[family], label_scope='per-inner-fit L1; shared step12Data evaluation L1',
            selection_loss='historical pooled unstandardized MSE over all inner validation rows',
            change_from_historical_runner='All QC, scaling, variance ranking, PCA and PCA-score scaling are fitted separately on current inner-training rows. Historical runners reused outer-training transforms and outer-L1 subsets. This is an old-configuration/budget control, not exact historical-prediction reproduction.',
            seed_rule='base=20261028+stable unit_id; sampler/MLP=base+outer_fold; MLP outer adds 1000*j for j=0..4',
            legacy_iteration_policy='GBM max3000/patience50, outer round_half_up(1.1*mean inner best); MLP max500/internal15% validation/patience20; fixed old-budget control, distinct from primary A1 policy',
            outer_MLP_failure_rule='historical mean of finite seed predictions; n_refit_ok reports any omitted failed seed',
            historical_sources={name: value for name, value in data.rt.sources.items() if name.startswith('secondary_')},
            script_sha256=_sha(__file__), python=sys.version,
            environment={name: _version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'optuna', 'lightgbm', 'xgboost')},
            actual_primary_tests_run=0, gate4_complete=False,
            seconds_total=time.perf_counter()-started, cpu_seconds_total=time.process_time()-cpu_start))
