"""step12 reusable tuning engine; fitting is supplied by family adapters.

Only six inner folds enter this API. Adapters must return the exact rows used
for fitting/features and implement early stopping with the supplied patience.
Callbacks must not close over outer-test data. Scope assertions additionally
guard declared fitting rows; this interface alone cannot audit arbitrary code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

BASE_SEED = 20261028


class CandidateUnavailable(ValueError):
    """A scientifically undefined candidate, with no fabricated prediction."""


def canonical(params):
    return json.dumps(params, sort_keys=True, separators=(',', ':'), allow_nan=False)


def array_hash(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


@dataclass(frozen=True)
class Unit:
    tissue: str
    target: str
    scheme: str
    outer_fold: int
    family: str
    unit_id: int

    @property
    def seed(self):
        return BASE_SEED + self.unit_id


@dataclass
class FoldScope:
    train: np.ndarray
    validation: np.ndarray
    outer_test: np.ndarray
    index: int

    def __post_init__(self):
        self.train = np.asarray(self.train, dtype=np.int64)
        self.validation = np.asarray(self.validation, dtype=np.int64)
        self.outer_test = np.asarray(self.outer_test, dtype=np.int64)
        for label, rows in [('train', self.train), ('validation', self.validation), ('outer_test', self.outer_test)]:
            if rows.ndim != 1 or len(np.unique(rows)) != len(rows):
                raise ValueError(f'{label}: nonunique/nonvector rows')
            rows.setflags(write=False)
        if not len(self.train) or not len(self.validation):
            raise ValueError('Empty training/validation fold')
        if set(self.train) & set(self.validation):
            raise ValueError('Inner training/validation overlap')
        if (set(self.train) | set(self.validation)) & set(self.outer_test):
            raise ValueError('Outer-test rows reached inner scope')

    def assert_fit_rows(self, rows, operation='fit'):
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or len(np.unique(rows)) != len(rows):
            raise AssertionError(f'{operation}: nonunique/nonvector rows')
        if not set(rows).issubset(set(self.train)):
            raise AssertionError(f'{operation}: rows outside current inner training split')
        if set(rows) & (set(self.validation) | set(self.outer_test)):
            raise AssertionError(f'{operation}: evaluation leakage')


@dataclass
class FoldResult:
    training_labels: np.ndarray
    validation_labels: np.ndarray
    validation_predictions: np.ndarray
    fit_rows: np.ndarray
    feature_rows: np.ndarray
    best_iteration: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class IterationPolicy:
    kind: str = 'none'

    @property
    def initial_cap(self):
        return {'none': None, 'tree': 5000, 'mlp': 2000}[self.kind]

    @property
    def extended_cap(self):
        return {'none': None, 'tree': 20000, 'mlp': 8000}[self.kind]

    @property
    def patience(self):
        return {'none': None, 'tree': 100, 'mlp': 30}[self.kind]


@dataclass
class GridAxis:
    name: str
    values: list
    kind: str = 'categorical'  # categorical, log, integer
    hard_low: float | None = None
    hard_high: float | None = None
    linear_edge: str | None = None

    def __post_init__(self):
        if self.name == 'alpha' and self.kind != 'categorical':
            self.hard_low = max(1e-15, self.hard_low) if self.hard_low is not None else 1e-15
        if self.name == 'h' and self.kind != 'categorical':
            self.hard_low = max(2. ** -12, self.hard_low) if self.hard_low is not None else 2. ** -12
            self.hard_high = min(2. ** 12, self.hard_high) if self.hard_high is not None else 2. ** 12
        if self.kind not in ('categorical', 'log', 'integer') or not self.values:
            raise ValueError('Invalid grid axis')
        if self.kind != 'categorical':
            self.values = sorted(set(self.values))
            if self.kind == 'log' and self.values[0] <= 0:
                raise ValueError('Log grid must be positive')
            if self.kind == 'integer' and any(int(v) != v for v in self.values):
                raise ValueError('Integer grid contains nonintegers')
            if self.hard_low is not None and self.values[0] < self.hard_low:
                raise ValueError('Initial grid below hard bound')
            if self.hard_high is not None and self.values[-1] > self.hard_high:
                raise ValueError('Initial grid above hard bound')

    def edges(self, value):
        if self.kind == 'categorical':
            return []
        return [side for side, edge in [('lower', self.values[0]), ('upper', self.values[-1])]
                if value == edge]

    def extend(self, sides):
        old = list(self.values)
        if self.kind == 'log':
            logs = np.log10(np.asarray(old, float))
            step = float(np.min(np.diff(logs))) if len(logs) > 1 else 0.25
            if step <= 0:
                raise ValueError('Invalid log grid spacing')
            for side in sides:
                edge = old[0] if side == 'lower' else old[-1]
                goal = edge / 1000 if side == 'lower' else edge * 1000
                if side == 'lower' and self.hard_low is not None:
                    goal = max(goal, self.hard_low)
                if side == 'upper' and self.hard_high is not None:
                    goal = min(goal, self.hard_high)
                direction = -1 if side == 'lower' else 1
                count = int(math.floor(abs(math.log10(goal / edge)) / step + 1e-9))
                self.values.extend(float(edge * 10 ** (direction * step * j)) for j in range(1, count + 1))
                self.values.append(float(goal))
            # Keep original numeric points exactly, avoiding cache/tie drift.
            merged = list(old)
            for value in sorted(self.values):
                if not any(math.isclose(value, v, rel_tol=1e-12, abs_tol=0) for v in merged):
                    merged.append(value)
            self.values = sorted(merged)
        elif self.kind == 'integer':
            lo, hi = int(old[0]), int(old[-1])
            if 'lower' in sides:
                new = max(1, lo // 2)
                if self.hard_low is not None:
                    new = max(new, math.ceil(self.hard_low))
                self.values.extend(range(new, lo))
            if 'upper' in sides:
                new = max(hi + 1, hi * 2)
                if self.hard_high is not None:
                    new = min(new, math.floor(self.hard_high))
                self.values.extend(range(hi + 1, new + 1))
            self.values = sorted(set(self.values))
        return self.values != old


@dataclass
class SearchDimension:
    kind: str  # float, int, categorical
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple | None = None
    hard_low: float | None = None
    hard_high: float | None = None
    linear_edge: str | None = None

    def suggest(self, trial, name):
        if self.kind == 'categorical':
            return trial.suggest_categorical(name, self.choices)
        if self.kind == 'int':
            return trial.suggest_int(name, int(self.low), int(self.high), log=self.log)
        if self.kind != 'float' or self.low is None or self.high is None or self.low >= self.high:
            raise ValueError('Invalid search dimension')
        return trial.suggest_float(name, self.low, self.high, log=self.log)

    def edges(self, value):
        # Protocol says continuous parameter extension, not categorical/int.
        if self.kind != 'float':
            return []
        lo, hi, x = float(self.low), float(self.high), float(value)
        if self.log:
            lo, hi, x = math.log(lo), math.log(hi), math.log(x)
        fraction = (x - lo) / (hi - lo)
        return [side for side, hit in [('lower', fraction <= .02), ('upper', fraction >= .98)] if hit]

    def extend(self, sides, log_factor=10.0, linear_width_factor=1.0):
        # Amplitude was unspecified in protocol; expose and record this convention.
        old = self.low, self.high
        width = self.high - self.low
        if 'lower' in sides:
            self.low = self.low / log_factor if self.log else self.low - width * linear_width_factor
            if self.hard_low is not None:
                self.low = max(self.low, self.hard_low)
        if 'upper' in sides:
            self.high = self.high * log_factor if self.log else self.high + width * linear_width_factor
            if self.hard_high is not None:
                self.high = min(self.high, self.hard_high)
        return old != (self.low, self.high)


def normalized_mse(result, scope):
    scope.assert_fit_rows(result.fit_rows, 'model fit')
    scope.assert_fit_rows(result.feature_rows, 'feature construction')
    ytr = np.asarray(result.training_labels, float)
    yva = np.asarray(result.validation_labels, float)
    pred = np.asarray(result.validation_predictions, float)
    if (ytr.ndim not in (1, 2) or yva.ndim != ytr.ndim
            or ytr.shape[0] != len(result.fit_rows) or yva.shape[0] != len(scope.validation)
            or pred.shape != yva.shape or (ytr.ndim == 2 and ytr.shape[1] != yva.shape[1])):
        raise ValueError('Prediction/label/fit-row length mismatch')
    single = ytr.ndim == 1
    if single:
        ytr, yva, pred = ytr[:, None], yva[:, None], pred[:, None]
    losses, scales, counts = [], [], []
    for column in range(ytr.shape[1]):
        finite_train = ytr[np.isfinite(ytr[:, column]), column]
        if len(finite_train) < 2:
            raise ValueError('Insufficient finite training labels for one target')
        scale = float(np.std(finite_train, ddof=0))
        keep = np.isfinite(yva[:, column])
        if not scale > 0 or not keep.any() or not np.isfinite(pred[keep, column]).all():
            raise ValueError('Nonfinite prediction, empty validation labels, or zero training SD')
        losses.append(float(np.mean(((pred[keep, column] - yva[keep, column]) / scale) ** 2)))
        scales.append(scale)
        counts.append(int(keep.sum()))
    # T11 selection is the mean of per-target standardized inner losses.
    return float(np.mean(losses)), scales[0] if single else scales, counts[0] if single else counts


def stability_decision(best_values, minimum=100, maximum=400):
    n = len(best_values)
    relative = None
    if n >= minimum and n > 50:
        before, after = best_values[n - 51], best_values[-1]
        if math.isfinite(before) and math.isfinite(after):
            relative = max(0., (before - after) / max(abs(before), np.finfo(float).tiny))
            if relative < .005:
                return True, 'relative_improvement_below_0.5_percent_over_last_50', relative
    if n >= maximum:
        return True, 'maximum_trials', relative
    return False, None, relative


class RecordSink:
    """Optional per-trial immutable checkpoints. Caller chooses the allowed root."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def __call__(self, row):
        path = self.root / f"trial_{row['trial_id']:06d}.json"
        with path.open('x', encoding='utf-8') as handle:
            json.dump(row, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')


class TuningEngine:
    def __init__(self, unit, folds, fit_callback, *, iteration_policy=None,
                 simplicity_key=None, record_callback=None):
        if len(folds) != 6 or sorted(f.index for f in folds) != list(range(6)):
            raise ValueError('step12 requires exactly six indexed inner folds')
        validation = np.concatenate([f.validation for f in folds])
        if len(np.unique(validation)) != len(validation):
            raise ValueError('Inner validation rows must occur exactly once across six folds')
        if any(not np.array_equal(f.outer_test, folds[0].outer_test) for f in folds):
            raise ValueError('Inner folds disagree on outer-test identities')
        self.unit, self.folds, self.fit_callback = unit, list(folds), fit_callback
        self.iteration = iteration_policy or IterationPolicy()
        self.simplicity_key = simplicity_key
        self.record_callback = record_callback
        self.records = []

    def evaluate(self, params, trial_id, trial=None, phase=0):
        started = time.perf_counter()
        losses, iterations, details = [], [], []
        pruned = False
        unavailable = None
        for scope in self.folds:
            seed = (self.unit.seed + trial_id * 1009 + scope.index * 9176) % (2 ** 32)
            cap = self.iteration.initial_cap
            attempts = []
            while True:
                fit_start = time.perf_counter()
                try:
                    result = self.fit_callback(dict(params), scope, seed, cap, self.iteration.patience)
                except CandidateUnavailable as exc:
                    unavailable = dict(fold=scope.index, reason=str(exc))
                    break
                loss, scale, nval = normalized_mse(result, scope)
                iteration = result.best_iteration
                if cap is not None and (iteration is None or int(iteration) != iteration or not 1 <= iteration <= cap):
                    raise ValueError('Iterative adapter must return 1-based best_iteration within cap')
                if iteration is not None and (int(iteration) != iteration or iteration < 1):
                    raise ValueError('best_iteration must be a positive 1-based integer')
                attempts.append(dict(cap=cap, best_iteration=iteration,
                                     seconds=time.perf_counter() - fit_start))
                if cap is not None and iteration == cap and cap == self.iteration.initial_cap:
                    cap = self.iteration.extended_cap
                    continue
                unresolved = (iteration == cap if cap is not None else
                              bool(result.metadata.get('iteration_edge_unresolved',
                                   result.metadata.get('edge_unresolved', False))))
                break
            if unavailable is not None:
                break
            losses.append(loss)
            iterations.append(iteration)
            details.append(dict(fold=scope.index, training_std=scale, n_eval=nval,
                                fit_rows_sha256=array_hash(result.fit_rows),
                                feature_rows_sha256=array_hash(result.feature_rows),
                                validation_rows_sha256=array_hash(scope.validation),
                                seed=seed, attempts=attempts, iteration_edge_unresolved=unresolved,
                                adapter_metadata=result.metadata))
            if trial is not None:
                trial.report(float(np.mean(losses)), step=scope.index)
                if trial.should_prune():
                    pruned = True
                    break
        row = dict(**asdict(self.unit), trial_id=trial_id, trial_position=trial_id + 1,
                   params=params, params_json=canonical(params), phase=phase,
                   inner_losses=losses, mean_inner_loss=float(np.mean(losses)) if losses else None,
                   pruned=pruned, state='UNAVAILABLE' if unavailable else ('PRUNED' if pruned else 'COMPLETE'),
                   unavailable=unavailable,
                   n_iter_best=iterations, seconds=time.perf_counter() - started,
                   seed=self.unit.seed, fold_details=details)
        for index in range(6):
            row[f'inner_loss_fold{index + 1}'] = losses[index] if index < len(losses) else None
        self.records.append(row)
        if self.record_callback:
            self.record_callback(row)
        if pruned or (unavailable and trial is not None):
            import optuna
            raise optuna.TrialPruned()
        return row

    def select(self, *, edges, extensions, stop_reason, search_metadata=None, tie_key=None):
        completed = [r for r in self.records if r['state'] == 'COMPLETE']
        if not completed:
            raise RuntimeError('No complete six-fold trial')
        sort_key = lambda r: (r['mean_inner_loss'], tie_key(r['params']) if tie_key else (), r['trial_id'])
        best = min(completed, key=sort_key)
        se = float(np.std(best['inner_losses'], ddof=1) / math.sqrt(6))
        eligible = [r for r in completed if r['mean_inner_loss'] <= best['mean_inner_loss'] + se]
        sensitive = (min(eligible, key=lambda r: (self.simplicity_key(r['params']), r['mean_inner_loss'], r['trial_id']))
                     if self.simplicity_key else None)
        valid_iter = [i for i in best['n_iter_best'] if i is not None]
        raw_median = float(np.median(valid_iter)) if valid_iter else None
        selected = dict(**asdict(self.unit), params=best['params'], mean_inner_loss=best['mean_inner_loss'],
                        best_trial_id=best['trial_id'], best_trial_position=best['trial_id'] + 1,
                        n_trials=len(self.records), n_completed=len(completed),
                        best_trial_position_fraction=(best['trial_id'] + 1) / len(self.records),
                        edge_flags=edges, extensions=extensions,
                        stop_reason=stop_reason, seed=self.unit.seed,
                        iteration_edge_unresolved=any(d['iteration_edge_unresolved'] for d in best['fold_details']),
                        inner_best_iterations=best['n_iter_best'],
                        median_inner_best_iteration=raw_median,
                        refit_iterations=max(1, int(np.rint(raw_median))) if valid_iter else None,
                        refit_integer_rounding='numpy.rint of six-fold median',
                        one_se_threshold=best['mean_inner_loss'] + se,
                        one_se_params=sensitive['params'] if sensitive else None,
                        one_se_status='selected_for_separate_sensitivity_refit' if sensitive else 'caller_must_supply_family_simplicity_order',
                        converged=not edges and not any(d['iteration_edge_unresolved'] for d in best['fold_details']),
                        seconds_total=sum(r['seconds'] for r in self.records),
                        search_metadata=search_metadata or {})
        return dict(selected=selected, records=self.records)

    def grid(self, axes, *, fixed=None, max_extensions=3, tie_key=None):
        if self.records:
            raise RuntimeError('Use a fresh engine for each independent tuning run')
        if max_extensions != 3:
            raise ValueError('Locked protocol requires at most three grid extensions')
        fixed = dict(fixed or {})
        evaluated = set()
        history = []
        initial = {axis.name: list(axis.values) for axis in axes}
        for extension in range(max_extensions + 1):
            for values in itertools.product(*(axis.values for axis in axes)):
                params = dict(fixed, **dict(zip((a.name for a in axes), values)))
                token = canonical(params)
                if token not in evaluated:
                    self.evaluate(params, len(self.records), phase=extension)
                    evaluated.add(token)
            completed = [r for r in self.records if r['state'] == 'COMPLETE']
            if not completed:
                raise CandidateUnavailable('No complete six-fold candidate in grid')
            best = min(completed, key=lambda r: (r['mean_inner_loss'], tie_key(r['params']) if tie_key else (), r['trial_id']))
            edges = {axis.name: axis.edges(best['params'][axis.name]) for axis in axes}
            edges = {name: sides for name, sides in edges.items() if sides}
            if not edges or extension == max_extensions:
                break
            changed = False
            changes = {}
            for axis in axes:
                if axis.name in edges:
                    before = list(axis.values)
                    did_change = axis.extend(edges[axis.name])
                    changed |= did_change
                    changes[axis.name] = dict(before=before, after=list(axis.values), sides=edges[axis.name], changed=did_change)
            if not changed:
                break
            history.append(changes)
        linear = {a.name: bool(a.linear_edge and a.linear_edge in a.edges(best['params'][a.name])) for a in axes if a.linear_edge}
        return self.select(edges=edges, extensions=history,
                           stop_reason='grid_exhausted_after_expansion' if not edges else 'grid_edge_unresolved',
                           tie_key=tie_key, search_metadata=dict(initial_axes=initial,
                               final_axes={a.name: a.values for a in axes}, most_linear_edge=linear))

    def optuna(self, dimensions, *, fixed=None, log_expansion_factor=10.,
               linear_width_factor=1., storage=None, study_name=None):
        import optuna
        if self.records:
            raise RuntimeError('Use a fresh engine for each independent tuning run')
        if log_expansion_factor <= 1 or linear_width_factor <= 0:
            raise ValueError('Invalid explicit range-expansion amplitude')
        maximum = 200 if self.unit.family in {'T8', 'T9', 'G8', 'G9'} else 400
        study = optuna.create_study(direction='minimize',
                                   sampler=optuna.samplers.TPESampler(seed=self.unit.seed),
                                   pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
                                   storage=storage, study_name=study_name, load_if_exists=False)
        fixed = dict(fixed or {})
        for name, dimension in dimensions.items():
            if name == 'alpha' and dimension.kind == 'float':
                dimension.hard_low = max(1e-15, dimension.hard_low) if dimension.hard_low is not None else 1e-15
                if dimension.low < dimension.hard_low:
                    raise ValueError('Initial alpha range below protocol hard lower bound')
        best_values = []
        phases = []
        history = []
        initial = {name: asdict(dim) for name, dim in dimensions.items()}
        phase = 0
        stop_reason = None
        relative = None

        def objective(trial):
            params = dict(fixed, **{name: dim.suggest(trial, name) for name, dim in dimensions.items()})
            return self.evaluate(params, trial.number, trial, phase)['mean_inner_loss']

        for _ in range(maximum):
            study.optimize(objective, n_trials=1, show_progress_bar=False)
            complete = [t.value for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            best_values.append(min(complete) if complete else math.inf)
            stop, stop_reason, relative = stability_decision(best_values, 100, maximum)
            if stop:
                break
        phases.append(dict(phase=0, n_trials=len(study.trials), stop_reason=stop_reason, relative_improvement=relative))
        for phase in range(1, 3):
            edges = {name: dim.edges(study.best_params[name]) for name, dim in dimensions.items()}
            edges = {name: sides for name, sides in edges.items() if sides}
            if not edges:
                break
            changes = {}
            for name, sides in edges.items():
                dim = dimensions[name]
                before = asdict(dim)
                if dim.extend(sides, log_expansion_factor, linear_width_factor):
                    changes[name] = dict(before=before, after=asdict(dim), sides=sides)
            if not changes:
                break
            history.append(changes)
            before_n = len(study.trials)
            study.optimize(objective, n_trials=100, show_progress_bar=False)
            phases.append(dict(phase=phase, n_trials=len(study.trials) - before_n,
                               stop_reason='100_additional_trials_for_expanded_search'))
        edges = {name: dim.edges(study.best_params[name]) for name, dim in dimensions.items()}
        edges = {name: sides for name, sides in edges.items() if sides}
        linear = {name: bool(dim.linear_edge and dim.linear_edge in dim.edges(study.best_params[name]))
                  for name, dim in dimensions.items() if dim.linear_edge}
        output = self.select(edges=edges, extensions=history, stop_reason=stop_reason,
                             search_metadata=dict(optuna_version=optuna.__version__,
                                 sampler='TPESampler', pruner='MedianPruner', n_warmup_steps=2,
                                 minimum_trials=100, maximum_initial_trials=maximum,
                                 phases=phases, initial_dimensions=initial,
                                 final_dimensions={name: asdict(dim) for name, dim in dimensions.items()},
                                 range_extension_convention=dict(log_factor=log_expansion_factor,
                                     linear_width_factor=linear_width_factor,
                                     note='Expansion amplitude unspecified by locked protocol; explicit implementation convention'),
                                 most_linear_edge=linear))
        output['selected']['initial_search_converged'] = stop_reason != 'maximum_trials'
        output['selected']['converged'] &= output['selected']['initial_search_converged']
        return output


def write_tuning_outputs(directory, result):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    selected = result['selected']
    path = directory / 'tuning_selected.json'
    with path.open('x', encoding='utf-8') as handle:
        json.dump(selected, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    fields = ['tissue', 'target', 'scheme', 'outer_fold', 'family', 'trial_id', 'params_json']
    fields += [f'inner_loss_fold{i}' for i in range(1, 7)]
    fields += ['mean_inner_loss', 'pruned', 'n_iter_best', 'seconds', 'seed', 'phase', 'state', 'trial_position']
    with (directory / 'tuning_records.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in result['records']:
            values = {key: row.get(key) for key in fields}
            values['n_iter_best'] = json.dumps(values['n_iter_best'])
            writer.writerow(values)
    # CSV row stores structured fields as valid JSON strings.
    with (directory / 'tuning_selected.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected))
        writer.writeheader()
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in selected.items()})
