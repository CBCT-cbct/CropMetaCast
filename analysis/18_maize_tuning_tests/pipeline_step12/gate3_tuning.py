"""G3: real synthetic ridge fits, adaptive search, pruning and leakage checks.

No study data/model family is trained. The synthetic outer-test rows have no
feature/label arrays at all, so the fit callbacks cannot read those observations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

sys.dont_write_bytecode = True
DEFAULT_DEPENDENCIES = Path('data/cubic/external/step12/python_deps')
if DEFAULT_DEPENDENCIES.is_dir():
    sys.path.insert(0, str(DEFAULT_DEPENDENCIES))

import numpy as np
from tuning_tuning import (CandidateUnavailable, FoldResult, FoldScope, GridAxis, IterationPolicy,
                        RecordSink, SearchDimension, TuningEngine, Unit,
                        normalized_mse, stability_decision, write_tuning_outputs)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def synthetic_ridge():
    # This fixed synthetic design has a minimum near 1e-11 on a decade grid,
    # far below the initial 1e-7 lower bound. Data seed is predeclared here.
    rng = np.random.default_rng(20261029)
    x = rng.normal(size=(84, 8)) * 1e-4
    coefficient = rng.normal(size=8)
    signal = x @ coefficient
    y = signal + rng.normal(size=84) * np.std(signal) * .1
    validations = np.array_split(rng.permutation(84), 6)
    scopes = [FoldScope(np.setdiff1d(np.arange(84), val), val, np.arange(84, 96), k)
              for k, val in enumerate(validations)]
    x.setflags(write=False)
    y.setflags(write=False)
    accesses = []

    def fit(params, scope, seed, cap, patience):
        scope.assert_fit_rows(scope.train, 'synthetic training centering/fit')
        tr, va = scope.train, scope.validation
        # Only inner rows exist in x/y; any outer-test index would raise.
        train_x, val_x, train_y, val_y = x[tr], x[va], y[tr], y[va]
        accesses.append(dict(train=tr.tolist(), validation=va.tolist(), seed=seed))
        mean_x, mean_y = train_x.mean(0), train_y.mean()
        centered = train_x - mean_x
        rhs = centered.T @ (train_y - mean_y)
        coef = np.linalg.solve(centered.T @ centered + len(tr) * params['alpha'] * np.eye(x.shape[1]), rhs)
        pred = (val_x - mean_x) @ coef + mean_y
        return FoldResult(train_y, val_y, pred, tr, tr,
                          metadata=dict(solver='centered exact linear ridge', alpha_per_training_sample=params['alpha']))

    return x, y, scopes, fit, accesses


def actual_iterative_linear(scope, cap, patience):
    # A genuine one-parameter squared-loss fit with a deliberately small step.
    # Validation loss improves throughout both caps; early stopping therefore
    # selects the last fitted step and tests A1's unresolved-edge report.
    x = np.linspace(-1, 1, 84)
    y = 2 * x
    tr, va = scope.train, scope.validation
    scope.assert_fit_rows(tr, 'iterative linear fitting')
    slope, best_slope, best_loss, best_step, stale = 0., 0., float('inf'), 0, 0
    mean_x2 = float(np.mean(x[tr] ** 2))
    validation_mean_x2 = float(np.mean(x[va] ** 2))
    for step in range(1, cap + 1):
        gradient = 2 * mean_x2 * (slope - 2)
        slope -= 1e-5 * gradient
        loss = (slope - 2) ** 2 * validation_mean_x2
        if loss < best_loss:
            best_loss, best_slope, best_step, stale = loss, slope, step, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return FoldResult(y[tr], y[va], best_slope * x[va], tr, tr, best_step,
                      dict(solver='actual scalar gradient descent', patience=patience))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    started = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = args.out / 'gates' / ('g3_' + stamp)
    directory.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(name, passed, **details):
        checks.append(dict(name=name, passed=bool(passed), **details))

    x, y, scopes, fit, accesses = synthetic_ridge()
    unit = Unit('synthetic', 'linear_signal', 'fixed_6fold', 0, 'T1', 900001)
    grid = TuningEngine(unit, scopes, fit, simplicity_key=lambda p: -p['alpha'],
                        record_callback=RecordSink(directory / 'grid_trials'))
    result = grid.grid([GridAxis('alpha', [1e-7, 1e-6, 1e-5, 1e-4, 1e-3], 'log')])
    selected = result['selected']
    write_tuning_outputs(directory / 'grid', result)
    def availability_fit(params, scope, seed, cap, patience):
        if params['available'] is False:
            raise CandidateUnavailable('Explicit absent feature set; no zero/fake predictions')
        return fit(params, scope, seed, cap, patience)
    available = TuningEngine(unit, scopes, availability_fit, simplicity_key=lambda p: -p['alpha'])
    availability = available.grid([GridAxis('available', [False, True])], fixed={'alpha': 1e-11})
    check('unavailable_candidates_excluded_without_fake_predictions',
          [r['state'] for r in availability['records']] == ['UNAVAILABLE', 'COMPLETE']
          and availability['records'][0]['inner_losses'] == []
          and availability['selected']['params']['available'] is True,
          actual_complete_ridge_folds=len(availability['records'][1]['inner_losses']))
    oracle = {}
    for alpha in 10. ** np.arange(-15, -2):
        losses = [normalized_mse(fit({'alpha': float(alpha)}, scope, unit.seed, None, None), scope)[0]
                  for scope in scopes]
        oracle[float(alpha)] = float(np.mean(losses))
    oracle_best = min(oracle, key=oracle.get)
    check('real_ridge_optimum_below_initial_grid_found',
          selected['params']['alpha'] < 1e-7 and math_close(selected['params']['alpha'], oracle_best)
          and not selected['edge_flags'], selected_alpha=selected['params']['alpha'],
          oracle_alpha=oracle_best, extensions=len(selected['extensions']),
          mean_standardized_inner_mse=selected['mean_inner_loss'])
    expected_losses = [normalized_mse(fit(selected['params'], scope, unit.seed, None, None), scope)[0] for scope in scopes]
    check('six_fold_mse_uses_own_training_sd',
          abs(np.mean(expected_losses) - selected['mean_inner_loss']) < 1e-14,
          fold_losses=expected_losses, aggregate='unweighted mean across six standardized fold MSEs')
    multitask_losses = []
    for scope in scopes:
        scalar = fit(selected['params'], scope, unit.seed, None, None)
        multi = FoldResult(np.column_stack([scalar.training_labels, scalar.training_labels * 1000 + 7]),
                           np.column_stack([scalar.validation_labels, scalar.validation_labels * 1000 + 7]),
                           np.column_stack([scalar.validation_predictions, scalar.validation_predictions * 1000 + 7]),
                           scalar.fit_rows, scalar.feature_rows)
        multitask_losses.append(normalized_mse(multi, scope)[0])
    check('multitask_standardization_equal_target_weight',
          np.max(np.abs(np.asarray(multitask_losses) - expected_losses)) < 1e-12,
          two_targets='same genuine ridge predictions in units differing by 1000 and offset 7')
    check('one_se_sensitivity_uses_declared_simpler_order',
          selected['one_se_params']['alpha'] >= selected['params']['alpha'],
          selected=selected['params'], one_se=selected['one_se_params'])

    integer_axis = GridAxis('components', [1, 2, 3], 'integer', hard_low=1, hard_high=10)
    integer_axis.extend(['upper'])
    check('integer_edge_extension_doubles_range', integer_axis.values == [1, 2, 3, 4, 5, 6],
          extended_values=integer_axis.values)
    bounded = GridAxis('alpha', [1e-15, 1e-14], 'log')
    bounded.extend(['lower'])
    check('alpha_hard_floor_preserved', bounded.values[0] == 1e-15)
    bandwidth = GridAxis('h', [2. ** -6, 2. ** 6], 'log')
    bandwidth.extend(['lower', 'upper'])
    check('bandwidth_hard_bounds_preserved', min(bandwidth.values) >= 2. ** -12 and max(bandwidth.values) <= 2. ** 12)

    exceptions = {}
    for label, bad in [('outer_test', np.r_[scopes[0].train, 84]),
                       ('validation', np.r_[scopes[0].train, scopes[0].validation[0]])]:
        try:
            scopes[0].assert_fit_rows(bad, label)
        except AssertionError:
            exceptions[label] = True
        else:
            exceptions[label] = False
    check('outer_test_and_validation_fit_leakage_rejected', all(exceptions.values()), rejected=exceptions)
    try:
        bad_result = fit({'alpha': 1e-11}, scopes[0], unit.seed, None, None)
        bad_result.feature_rows = np.r_[scopes[0].train, scopes[0].validation[0]]
        normalized_mse(bad_result, scopes[0])
    except AssertionError:
        feature_rejected = True
    else:
        feature_rejected = False
    check('feature_screening_validation_leakage_rejected', feature_rejected)

    stops = {
        '99_constant_trials': stability_decision([1.] * 99),
        '100_constant_trials': stability_decision([1.] * 100),
        '100_improving_trials': stability_decision(list(np.linspace(2., 1., 100))),
        '400_improving_trials': stability_decision(list(np.linspace(2., 1., 400))),
        '200_forest_improving_trials': stability_decision(list(np.linspace(2., 1., 200)), maximum=200),
    }
    check('minimum_stability_and_budget_rules',
          not stops['99_constant_trials'][0] and stops['100_constant_trials'][0]
          and not stops['100_improving_trials'][0]
          and stops['400_improving_trials'][1] == 'maximum_trials'
          and stops['200_forest_improving_trials'][1] == 'maximum_trials', cases=stops)

    iterative = {}
    for kind in ('tree', 'mlp'):
        policy = IterationPolicy(kind)

        def iterative_fit(params, scope, seed, cap, patience):
            return actual_iterative_linear(scope, cap, patience)

        engine = TuningEngine(Unit('synthetic', 'iterative_linear', 'fixed_6fold', 0,
                                   'T6' if kind == 'tree' else 'T10', 900010),
                              scopes, iterative_fit, iteration_policy=policy)
        outcome = engine.grid([GridAxis('learning_rate', [1e-5])])
        write_tuning_outputs(directory / ('iteration_' + kind), outcome)
        attempts = outcome['records'][0]['fold_details']
        passed = (all([a['cap'] for a in detail['attempts']] == [policy.initial_cap, policy.extended_cap]
                      for detail in attempts)
                  and outcome['selected']['iteration_edge_unresolved']
                  and outcome['selected']['refit_iterations'] == policy.extended_cap)
        check('A1_' + kind + '_cap_refit_and_unresolved_reporting', passed,
              caps=[policy.initial_cap, policy.extended_cap], refit_iterations=outcome['selected']['refit_iterations'])
        iterative[kind] = outcome['selected']
    handled_calls = []

    def adapter_handles_A1(params, scope, seed, cap, patience):
        if cap is not None or patience is not None:
            raise AssertionError('Engine must not retry a backend that owns A1')
        handled_calls.append(scope.index)
        outcome = actual_iterative_linear(scope, 20000, 100)
        outcome.metadata['edge_unresolved'] = True
        outcome.metadata['early_stopping_handled_by_adapter'] = True
        return outcome

    handled = TuningEngine(Unit('synthetic', 'backend_A1', 'fixed_6fold', 0, 'T6', 900011),
                           scopes, adapter_handles_A1).grid([GridAxis('learning_rate', [1e-5])])
    check('backend_owned_A1_not_retried_by_engine', len(handled_calls) == 6
          and handled['selected']['iteration_edge_unresolved']
          and handled['selected']['refit_iterations'] == 20000,
          actual_fit_calls=len(handled_calls), inherited_unresolved=True)

    try:
        import optuna
    except ImportError as exc:
        check('Optuna_real_model_search', False, error=str(exc),
              reason='Optuna dependency unavailable; no replacement/fake study used')
        optuna_version = None
        optuna_selected = None
    else:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        optuna_version = optuna.__version__
        tuner = TuningEngine(Unit('synthetic', 'linear_signal', 'fixed_6fold', 0, 'T4', 900020), scopes, fit,
                             simplicity_key=lambda p: -p['alpha'],
                             record_callback=RecordSink(directory / 'optuna_trials'))
        tuned = tuner.optuna({'alpha': SearchDimension('float', 1e-7, 1e-5, log=True,
                                                       hard_low=1e-15, hard_high=1e3, linear_edge='lower')})
        write_tuning_outputs(directory / 'optuna', tuned)
        optuna_selected = tuned['selected']
        phases = optuna_selected['search_metadata']['phases']
        check('Optuna_real_model_search', True, version=optuna_version,
              n_trials=optuna_selected['n_trials'], n_complete=optuna_selected['n_completed'])
        check('Optuna_stop_and_extension_budgets',
              100 <= phases[0]['n_trials'] <= 400
              and len(phases) <= 3 and all(p['n_trials'] == 100 for p in phases[1:])
              and optuna_selected['n_trials'] == sum(p['n_trials'] for p in phases), phases=phases)
        check('Optuna_two_edge_extensions_exercised', len(optuna_selected['extensions']) == 2,
              extensions=len(optuna_selected['extensions']), final_edge_flags=optuna_selected['edge_flags'])
        pruned = [row for row in tuned['records'] if row['pruned']]
        check('MedianPruner_warmup_two_inner_steps', bool(pruned) and all(len(row['inner_losses']) >= 3 for row in pruned),
              pruned_trials=len(pruned), minimum_observed_inner_folds=min((len(row['inner_losses']) for row in pruned), default=None))
        check('Optuna_best_trial_position_recorded',
              1 <= optuna_selected['best_trial_position'] <= optuna_selected['n_trials']
              and abs(optuna_selected['best_trial_position_fraction'] - optuna_selected['best_trial_position'] / optuna_selected['n_trials']) < 1e-15,
              best_trial_position=optuna_selected['best_trial_position'], total=optuna_selected['n_trials'])
    check('real_fit_callbacks_only_read_inner_population',
          all(all(row < len(x) for row in access['train'] + access['validation']) for access in accesses),
          actual_ridge_fit_calls=len(accesses), available_feature_rows=len(x),
          outer_test_identifiers=list(range(84, 96)), outer_test_features_or_labels_created=False)
    report = dict(gate='G3', status='pass' if all(c['passed'] for c in checks) else 'fail',
                  generated_at_utc=datetime.now(timezone.utc).isoformat(),
                  runtime=dict(python=sys.version, numpy=np.__version__, optuna=optuna_version,
                               platform=platform.platform()),
                  script_hashes={p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('tuning_tuning.py')]},
                  checks=checks, outputs=str(directory), grid_selected=selected,
                  optuna_selected=optuna_selected, iterative_selected=iterative,
                  seconds=time.perf_counter() - started,
                  limitations=['Family-specific fitting adapters require their own leakage/source audit (G4).',
                               'Optuna range-extension amplitude is an explicit configurable convention because the protocol did not state a multiplier.',
                               'Tree/MLP cap mechanics are exercised by genuine scalar gradient descent, not production tree or neural models; production family timing/early-stop adapters belong to G5.'],
                  real_experiment_models_trained=False)
    dump_new(directory / 'gate3_result.json', report)
    canonical = args.out / 'gate3_result.json'
    if not canonical.exists():
        dump_new(canonical, report)
    print(json.dumps(dict(status=report['status'], checks=len(checks),
                          failed=[c['name'] for c in checks if not c['passed']],
                          report=str(directory / 'gate3_result.json'), seconds=report['seconds']), ensure_ascii=True, indent=2))
    return 0 if report['status'] == 'pass' else 2


def math_close(first, second):
    return abs(first - second) <= 1e-10 * max(abs(first), abs(second))


if __name__ == '__main__':
    raise SystemExit(main())
