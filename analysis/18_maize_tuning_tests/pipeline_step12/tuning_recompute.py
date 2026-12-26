"""Independent step12 audit. No runtime modules are imported or executed.

Default command only builds the map. Real-label scoring requires --mode final.
Stack specification: handoff 6.3; runtime_v3/tuning_combine.py:118-375 and
tuning_postprocess.py:170-217,268-292 (read as format/specification references).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path, PurePosixPath

EXTERNAL = Path(r'data/cubic/external/step12_recompute')
REPORT = Path(r'maize_project/reports/step12_20261028/recompute')
WORK = Path(r'work/tuning_recompute')
os.environ['TMP'] = os.environ['TEMP'] = str(EXTERNAL / 'tmp')
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import re
import shlex
import subprocess
import tarfile
import time

import numpy as np
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits, threadpool_info

REMOTE = 'cubic_step12/root_mirror/run'
PROTOCOL_SHA = '2d0eb771b6de307e6b754fbbb6385b504ab16bee9cd625483df371d1cd411eb3'
WEIGHT_SHA = {'leaf': 'f7028e3af4243209a56ecdfa93b62bc283c075202b3a54a9866178f095611cf9',
              'kernel': 'b3bae1c3367670d48db919e30ff5e92a4eded4789e86f8159994d1dca65009d5'}
FAMILY_SIZES = {'F12a': 10, 'F12b': 10, 'F12c': 18, 'F12d': 12}
RIDGE_GRID = 10.0 ** np.linspace(-4, 2, 13)
G_POOL = tuple('G' + str(i) for i in range(1, 12))
T_POOL = tuple('T' + str(i) for i in range(1, 12))
MAX_BUNDLE = 128 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def safe_output(path):
    path = Path(path).resolve()
    require(any(path.is_relative_to(root.resolve()) for root in (REPORT, EXTERNAL, WORK)),
            'Output is outside the three authorized roots')
    require(not set(path.parts).intersection({'.git', '.aws'}),
            'Protected output directory')
    return path


def write_json(path, value):
    path = safe_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    require(bool(rows), 'Refusing an empty result table')
    path = safe_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def slug(text):
    return re.sub(r'[^\w.-]+', '_', str(text)).strip('_') or 'empty'


def unit_path(job):
    family = 'Stack12' if job['operation'] == 'combine' else job['family']
    return '/'.join(('units', 'full', job['tissue'], slug(job['target']), job['scheme'],
                     job['labels'], f"outer_{job['outer_fold']:02d}", family))


def resolve_arm(test, side):
    label_text = test['train_labels']
    if ':' in label_text:
        labels = dict(part.split(':') for part in label_text.split(';'))
        label = labels[side]
    else:
        label = label_text
    text = test['arm_' + side]
    require_g11 = '(with G11)' in text
    model = text.replace('(with G11)', '').strip()
    words = model.rsplit(' ', 1)
    if len(words) == 2 and words[1] in ('L1', 'L2'):
        require(words[1] == label, 'Conflicting arm training-label declarations')
        model = words[0].strip()
    require(label in ('L1', 'L2'), 'Unknown training labels')
    return (test['tissue'], test['target'], test['scheme'], label, model), require_g11


def component_pool(model):
    if model == 'Stack12_GT':
        return sorted(G_POOL + T_POOL + ('C1',))
    if model in ('Stack12_G_leaf', 'Stack12_G_kernel'):
        return sorted(G_POOL)
    if model == 'Stack12_G_kernel+AMPset':
        return sorted(G_POOL + ('G12',))
    raise ValueError('Unknown Stack12 model: ' + model)


class Inventory:
    def __init__(self, data):
        self.jobs = data['jobs']
        self.by_key = {job['key']: job for job in self.jobs}
        require(len(self.by_key) == len(self.jobs), 'Duplicate inventory key')
        self.lookup = {}
        for job in self.jobs:
            key = tuple(job[k] for k in ('operation', 'tissue', 'target', 'scheme', 'labels', 'outer_fold', 'family'))
            require(key not in self.lookup, 'Duplicate inventory context')
            self.lookup[key] = job

    def find(self, arm, fold):
        tissue, target, scheme, labels, model = arm
        if model.startswith('Stack12'):
            operation, family = 'combine', 'combinations'
        elif model.endswith('_oldgrid'):
            operation, family = 'baseline', 'old_baseline'
            require(labels == 'L1', 'Old-grid baselines must train on L1')
        else:
            operation, family = 'model', model
        key = (operation, tissue, target, scheme, labels, fold, family)
        require(key in self.lookup, 'Arm does not resolve to exactly one inventory unit: ' + str(key))
        return self.lookup[key]

    def component(self, arm, fold, family):
        tissue, target, scheme, labels, _ = arm
        if family == 'T11':
            target = '__multitask_leaf__'
        return self.lookup[('model', tissue, target, scheme, labels, fold, family)]


def arm_map(protocol, inventory, completed=()):
    tests = protocol['primary_tests']
    require(Counter(t['family'] for t in tests) == FAMILY_SIZES, 'Expected exactly 50 fixed primary tests')
    completed = set(completed)
    rows = []
    for index, test in enumerate(tests):
        for side in ('A', 'B'):
            arm, g11 = resolve_arm(test, side)
            for fold in range(7):
                job = inventory.find(arm, fold)
                pool = component_pool(arm[4]) if arm[4].startswith('Stack12') else []
                components = [inventory.component(arm, fold, name) for name in pool]
                require(not g11 or 'G11' in pool, 'Required G11 candidate is missing')
                require(set(j['key'] for j in components).issubset(job['dependencies']),
                        'Stack candidate pool disagrees with inventory dependencies')
                relative = unit_path(job)
                rows.append(dict(test_index=index, family=test['family'], tissue=arm[0], target=arm[1],
                    scheme=arm[2], side=side, arm=test['arm_' + side], model=arm[4], train_labels=arm[3],
                    evaluation_label='L1', outer_fold=fold, unit_id=job['unit_id'], unit_key=job['key'],
                    inventory_family=job['family'], unit_relative=relative, remote_unit=REMOTE+'/'+relative,
                    completion_relative=relative+'/completion.json',
                    checkpoint_locator='completion.checkpoint_relative (default checkpoint.npz)',
                    require_g11=g11, candidate_pool=json.dumps(pool),
                    component_unit_ids=json.dumps([j['unit_id'] for j in components]),
                    component_units=json.dumps([unit_path(j) for j in components]),
                    completion_present_at_snapshot=(relative.removeprefix('units/full/')+'/completion.json') in completed))
    require(len(rows) == 700, 'Expected 50 x 2 x 7 arm-map rows')
    return rows


def pooled_r2(y, predictions):
    y, predictions = np.asarray(y, float), np.asarray(predictions, float)
    require(y.ndim == 1 and predictions.shape == y.shape and len(y) > 1, 'R2 vector shape mismatch')
    require(np.isfinite(y).all() and np.isfinite(predictions).all(), 'Nonfinite R2 inputs')
    total = np.dot(y - y.mean(), y - y.mean())
    require(total > 0, 'R2 undefined for constant evaluation labels')
    residual = y - predictions
    return float(1.0 - np.dot(residual, residual) / total)


def bootstrap_r2(y, predictions, counts, columns=None, batch=256):
    """Count-weighted R2, with a separate weighted evaluation mean per draw.

    Columns refer to the original cohort order, NOT concatenated fold order.
    Counts already encode cluster resampling; no new random draws are made.
    """
    y, predictions = np.asarray(y, float), np.asarray(predictions, float)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    require(y.ndim == 1 and predictions.ndim == 2 and len(predictions) == len(y), 'Bootstrap shape mismatch')
    require(np.isfinite(y).all() and np.isfinite(predictions).all(), 'Nonfinite bootstrap data')
    require(counts.ndim == 2 and len(counts) > 0, 'Invalid count-weight matrix')
    columns = np.arange(len(y)) if columns is None else np.asarray(columns)
    require(columns.shape == y.shape and np.issubdtype(columns.dtype, np.integer), 'Invalid weight column indices')
    require(len(set(columns.tolist())) == len(columns) and np.all(columns >= 0)
            and np.all(columns < counts.shape[1]), 'Repeated or out-of-bounds weight columns')
    errors = np.square(predictions - y[:, None])
    result = np.empty((len(counts), predictions.shape[1]))
    for start in range(0, len(counts), batch):
        stop = min(start + batch, len(counts))
        weights = np.asarray(counts[start:stop, columns], dtype=float)
        require(np.isfinite(weights).all() and np.all(weights >= 0)
                and np.all(weights == np.floor(weights)), 'Weights must be nonnegative integer counts')
        mass = weights.sum(axis=1)
        require(np.all(mass > 0), 'Bootstrap replicate has no evaluation mass')
        center = weights.dot(y) / mass
        variance = weights.dot(np.square(y)) / mass - np.square(center)
        require(np.all(variance > 0), 'Bootstrap replicate has zero/negative evaluation variance')
        result[start:stop] = 1.0 - (weights.dot(errors) / mass[:, None]) / variance[:, None]
    require(np.isfinite(result).all(), 'Undefined bootstrap result')
    return result


def paired_contrast(y, a, b, counts, columns=None):
    r2_a, r2_b = pooled_r2(y, a), pooled_r2(y, b)
    samples = bootstrap_r2(y, np.column_stack((a, b)), counts, columns)
    differences = samples[:, 0] - samples[:, 1]
    low, high = np.quantile(differences, [.025, .975], method='linear')
    nonpositive = int(np.count_nonzero(differences <= 0))
    return dict(n=len(y), R2_A=r2_a, R2_B=r2_b, dR2=r2_a-r2_b,
                dR2_lo=float(low), dR2_hi=float(high), p=(nonpositive+1)/(len(counts)+1),
                bootstrap_nonpositive=nonpositive, bootstrap_B=len(counts))


def holm(pvalues):
    values = np.asarray(pvalues, float)
    require(values.ndim == 1 and np.isfinite(values).all()
            and np.all((values >= 0) & (values <= 1)), 'Invalid p values')
    answer = np.empty_like(values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=lambda k: (values[k], k))):
        previous = max(previous, (len(values) - rank) * float(values[index]))
        answer[index] = min(1.0, previous)
    return answer


def verdict(row):
    if row['p_holm'] < .05 and row['dR2'] >= .01 and row['dR2_lo'] > 0:
        return 'improvement'
    if row['dR2_hi'] < 0:
        return 'worse'
    return 'no clear change'


def fit_meta(x, y, method='nnls', penalty=None):
    """Unpenalized intercept; predictors centered, never variance-scaled."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.ndim == 2 and y.shape == (len(x),) and len(y) >= 2, 'Meta input shape mismatch')
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite meta fitting data')
    means, offset = x.mean(axis=0), y.mean()
    centered, response = x-means, y-offset
    if method == 'nnls':
        coefficients = nnls(centered, response)[0]
    elif method == 'ridge':
        require(penalty is not None and penalty > 0, 'Ridge penalty must be positive')
        normal = centered.T.dot(centered)
        normal.flat[::len(normal)+1] += penalty
        coefficients = np.linalg.solve(normal, centered.T.dot(response))
    else:
        raise ValueError('Unknown meta method')
    return coefficients, float(offset - means.dot(coefficients))


@dataclass
class StackResult:
    selected: tuple
    method: str
    penalty: float | None
    coefficients: np.ndarray
    intercept: float
    pred: np.ndarray
    oof: np.ndarray
    loss: float
    configurations: int


def stack12(components, y, fold_index, minimum_improvement=.005):
    """Forward selection over six held-out meta folds; no outer truth argument."""
    require(bool(components), 'Empty Stack12 pool')
    names = sorted(components)
    y, fold_index = np.asarray(y, float), np.asarray(fold_index)
    require(y.ndim == 1 and fold_index.shape == y.shape, 'Meta fold assignment shape mismatch')
    require(np.issubdtype(fold_index.dtype, np.integer) and set(fold_index.tolist()) == set(range(6)),
            'Exactly six nonempty inner folds are required')
    require(0 <= minimum_improvement <= 1, 'Invalid forward selection threshold')
    matrix = np.column_stack([components[name]['oof'] for name in names])
    require(matrix.shape == (len(y), len(names)) and not np.isinf(y).any(), 'Invalid OOF matrix')
    finite = np.isfinite(y)
    require(np.isfinite(matrix[finite]).all(), 'Missing component OOF predictions')
    folds = []
    for k in range(6):
        train = np.flatnonzero((fold_index != k) & finite)
        score = np.flatnonzero((fold_index == k) & finite)
        require(len(train) >= 2 and len(score) >= 1, 'Insufficient finite meta labels')
        sd = np.std(y[train])
        folds.append((train, score, 1.0 if sd < 1e-8 else sd))
    methods = [('nnls', None)] + [('ridge', float(p)) for p in RIDGE_GRID]
    cache = {}

    def evaluate(subset):
        key = tuple(sorted(subset))
        if key not in cache:
            z = matrix[:, [names.index(name) for name in key]]
            candidates = []
            for method, penalty in methods:
                crosspred = np.full(len(y), np.nan)
                losses = []
                for train, score, sd in folds:
                    coefficients, intercept = fit_meta(z[train], y[train], method, penalty)
                    crosspred[score] = z[score].dot(coefficients) + intercept
                    losses.append(float(np.mean(np.square((crosspred[score]-y[score])/sd))))
                loss = float(np.mean(losses))
                # Exact ties: NNLS, then larger ridge penalty; component name is handled below.
                rank = (loss, method != 'nnls', -(penalty or 0.0))
                candidates.append((rank, method, penalty, crosspred))
            cache[key] = min(candidates, key=lambda item: item[0])
        return cache[key]

    selected, best = (), None
    while len(selected) < len(names):
        choices = []
        for name in names:
            if name not in selected:
                subset = tuple(sorted((*selected, name)))
                candidate = evaluate(subset)
                choices.append((candidate[0], name, subset, candidate))
        _, _, proposed, candidate = min(choices, key=lambda item: (item[0], item[1]))
        if best is not None:
            old, new = best[0][0], candidate[0][0]
            if not (new < old and (old-new)/max(abs(old), np.finfo(float).tiny) >= minimum_improvement):
                break
        selected, best = proposed, candidate
    _, method, penalty, crosspred = best
    x = matrix[:, [names.index(name) for name in selected]]
    coefficients, intercept = fit_meta(x[finite], y[finite], method, penalty)
    # Only now read outer predictions. They cannot affect selection.
    outer = np.column_stack([components[name]['pred'] for name in selected])
    require(np.isfinite(outer).all(), 'Nonfinite selected outer predictions')
    return StackResult(selected, method, penalty, coefficients, intercept,
                       outer.dot(coefficients)+intercept, crosspred, best[0][0], len(cache)*len(methods))


def relative_path(path):
    parsed = PurePosixPath(path)
    require(not parsed.is_absolute() and '..' not in parsed.parts and '\\' not in path,
            'Unsafe source relative path')
    require(not any(part.lower() in ('auth.json', '.ssh', '.aws', '.git') for part in parsed.parts),
            'Credential/protected source path forbidden')
    return str(parsed)


class Files:
    """Read-only local or SSH source. SSH NPZ bytes stay in memory in final mode."""
    def __init__(self, root=REMOTE, host=None):
        self.root, self.host = str(root), host
        self.transferred = 0

    def read_many(self, paths):
        paths = list(dict.fromkeys(relative_path(p) for p in paths))
        if not paths:
            return {}
        if self.host is None:
            root = Path(self.root).resolve()
            result = {}
            for p in paths:
                source = (root/p).resolve()
                require(source.is_relative_to(root), 'Source symlink escaped run root')
                require(source.stat().st_size < MAX_BUNDLE, 'Source file is unexpectedly large')
                result[p] = source.read_bytes()
            require(sum(map(len, result.values())) <= MAX_BUNDLE, 'Local read batch is too large')
            return result
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', self.host) is not None, 'Invalid SSH alias')
        command = 'tar -cf - -C ' + shlex.quote(self.root) + ' -- ' + ' '.join(map(shlex.quote, paths))
        proc = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'UpdateHostKeys=no',
                                 '-o', 'ConnectTimeout=20', self.host, command],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            # Drain both pipes together: many missing completions can otherwise
            # fill stderr while stdout waits for EOF during final preflight.
            raw, error = proc.communicate(timeout=120)
            require(len(raw) <= MAX_BUNDLE, 'Remote batch exceeded memory limit')
            code = proc.returncode
            # No content of completion JSON/NPZ is printed on error.
            require(code == 0, 'Read-only SSH file batch failed (missing/incomplete units or transport); '
                    + error.decode(errors='replace')[:1200])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.transferred += len(raw)
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
            result = {}
            for member in archive:
                require(member.isfile() and member.name in paths, 'Unexpected member in read-only archive')
                require(member.size < MAX_BUNDLE, 'Oversized source file')
                result[member.name] = archive.extractfile(member).read()
        require(set(result) == set(paths), 'Missing files in read-only archive')
        return result

    def read(self, path):
        return self.read_many([path])[path]


def safe_completion(raw):
    """Drop precomputed scientific metrics before retaining any completion record."""
    data = json.loads(raw)
    allowed = ('status', 'fingerprint', 'unit', 'inputs_signature', 'script_hashes',
               'checkpoint_relative', 'checkpoint_sha256', 'tuning_budget_complete', 'models',
               'outer_test_labels_used_for_selection', 'permutation')
    result = {key: data[key] for key in allowed if key in data}
    if 'models' in result:
        result['models'] = {name: {k: entry[k] for k in
            ('prefix', 'candidate_pool', 'selected_components', 'selection_relative', 'selection_sha256') if k in entry}
            for name, entry in result['models'].items()}
    return result


def identity_digest(identity):
    payload = {key: value for key, value in identity.items() if key != 'fingerprint'}
    return digest(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                             allow_nan=False).encode())


class UnitReader:
    def __init__(self, source, *, permuted=False, source_hashes=None):
        self.source, self.permuted = source, permuted
        self.metadata, self.identities = {}, {}
        self.source_hashes = source_hashes
        self.manifest = []
        self.input_signature = None

    def preflight(self, jobs):
        unique = {unit_path(j): j for j in jobs}
        items = list(unique.items())
        for start in range(0, len(items), 40):
            chunk = items[start:start+40]
            files = [root + suffix for root, _ in chunk for suffix in
                     (('/completion.json',) if self.permuted else ('/completion.json', '/identity.json'))]
            raw = self.source.read_many(files)
            for root, job in chunk:
                record = safe_completion(raw[root+'/completion.json'])
                require(record.get('status') == 'complete' and record.get('tuning_budget_complete') is True,
                        'Incomplete/debug unit: ' + root)
                expected = dict(job, family='Stack12' if job['operation'] == 'combine' else job['family'], stage='full')
                for key in ('tissue', 'target', 'scheme', 'labels', 'outer_fold', 'family', 'stage'):
                    require(record['unit'].get(key) == expected[key], 'Unit context mismatch: '+root+' '+key)
                require(not record['unit'].get('debug_single_candidate'), 'Debug checkpoint forbidden')
                require(record.get('outer_test_labels_used_for_selection') is False, 'Outer-label selection contract missing')
                if self.permuted:
                    require(record.get('permutation', {}).get('all_metric_labels_permuted') is True,
                            'Dry run requires sanitized permuted checkpoints')
                else:
                    require('permutation' not in record, 'Final mode cannot consume dry-run data')
                    identity = json.loads(raw[root+'/identity.json'])
                    require(identity_digest(identity) == identity['fingerprint'] == record['fingerprint'],
                            'Identity fingerprint mismatch: '+root)
                    require(identity['config'] == record['unit'], 'Identity config mismatch')
                    require(identity['inputs_signature'] == record['inputs_signature'], 'Input signature mismatch')
                    if self.input_signature is None:
                        self.input_signature = record['inputs_signature']
                    require(record['inputs_signature'] == self.input_signature, 'Mixed input versions')
                    if self.source_hashes is not None:
                        for name, expected_hash in identity['script_hashes'].items():
                            require(self.source_hashes.get(name) == expected_hash, 'Runtime source drift: '+name)
                    self.identities[root] = identity
                self.metadata[root] = record
                self.manifest.append(dict(unit=root, completion_sha256=digest(raw[root+'/completion.json']),
                                          checkpoint_sha256=record['checkpoint_sha256'], fingerprint=record['fingerprint']))
        return self

    def load(self, jobs):
        roots = list(dict.fromkeys(unit_path(j) for j in jobs))
        paths = {}
        for root in roots:
            relative = relative_path(self.metadata[root].get('checkpoint_relative', 'checkpoint.npz'))
            paths[root] = root + '/' + relative
        raw = self.source.read_many(paths.values())
        result = {}
        for root, path in paths.items():
            require(digest(raw[path]) == self.metadata[root]['checkpoint_sha256'], 'Checkpoint SHA256 mismatch: '+root)
            with np.load(io.BytesIO(raw[path]), allow_pickle=False) as archive:
                # Deliberately omit corrected outer-training truth and all saved tuning metrics.
                keep = ('eval_rows', 'eval_ids', 'y_eval', 'core_train_rows', 'core_train_ids', 'core_ids',
                        'inner_fold_index', 'oof', 'oof_y_eval', 'pred', 'targets', 'fingerprint')
                result[root] = {k: archive[k] for k in archive.files if k in keep or re.fullmatch(r'model\d+_(pred|oof)', k)}
            require(str(result[root]['fingerprint'].item()) == self.metadata[root]['fingerprint'],
                    'NPZ fingerprint mismatch')
        return result


def positions(source, wanted, *, exact=True):
    source, wanted = np.asarray(source), np.asarray(wanted)
    require(source.ndim == wanted.ndim == 1 and len(set(source.tolist())) == len(source)
            and len(set(wanted.tolist())) == len(wanted), 'Duplicate/nonvector row identifiers')
    lookup = {item: i for i, item in enumerate(source.tolist())}
    require(set(wanted.tolist()).issubset(lookup) and (not exact or len(source) == len(wanted)), 'Row sets differ')
    return np.array([lookup[item] for item in wanted.tolist()], dtype=int)


def equal(a, b, message):
    require(np.array_equal(a, b, equal_nan=True) if np.asarray(a).dtype.kind in 'fc' else np.array_equal(a, b), message)


def target_column(cp, field, target):
    values = np.asarray(cp[field])
    targets = cp.get('targets')
    if targets is None:
        require(values.ndim == 1, 'Postprocess target must be a vector')
        return values
    targets = list(map(str, targets))
    require(target in targets and len(set(targets)) == len(targets), 'Checkpoint target mismatch')
    if values.ndim == 1:
        require(len(targets) == 1, 'Multi-target vector would flatten T11')
        return values
    require(values.ndim == 2 and values.shape[1] == len(targets), 'Multi-target shape mismatch')
    return values[:, targets.index(target)]


def project_components(checkpoints, jobs, reference, target):
    core, evaluation = reference['core_train_rows'], reference['eval_rows']
    truth, fold_assignment = None, None
    result = {}
    for job in jobs:
        family = job['family']
        cp = checkpoints[unit_path(job)]
        ci = positions(cp['core_train_rows'], core, exact=family != 'T11')
        ei = positions(cp['eval_rows'], evaluation, exact=family != 'T11')
        equal(cp['eval_ids'][ei], reference['eval_ids'], 'Component evaluation IDs disagree')
        equal(cp['core_train_ids'][ci], reference.get('core_ids', reference.get('core_train_ids')),
              'Component core IDs disagree')
        equal(target_column(cp, 'y_eval', target)[ei], target_column(reference, 'y_eval', target),
              'Component evaluation labels disagree')
        inner = target_column(cp, 'oof_y_eval', target)[ci]
        assignment = cp['inner_fold_index'][ci]
        if truth is None:
            truth, fold_assignment = inner, assignment
        else:
            equal(inner, truth, 'Component inner evaluation labels disagree')
            equal(assignment, fold_assignment, 'Component inner folds disagree')
        result[family] = {'oof': target_column(cp, 'oof', target)[ci],
                          'pred': target_column(cp, 'pred', target)[ei]}
    equal(truth, target_column(reference, 'oof_y_eval', target), 'Postprocess inner labels disagree')
    return result, truth, fold_assignment


def validate_geometry(cp, partition, fold, assignment=None):
    ids = np.asarray(partition['ids'], str)
    core, evaluation = cp['core_train_rows'], cp['eval_rows']
    for rows in (core, evaluation):
        require(np.issubdtype(rows.dtype, np.integer) and np.all((rows >= 0) & (rows < len(ids))),
                'Invalid cohort row indices')
        require(len(set(rows.tolist())) == len(rows), 'Duplicated checkpoint row')
    require(not set(core.tolist()) & set(evaluation.tolist()), 'Outer/core row overlap')
    equal(cp['eval_ids'], ids[evaluation], 'Evaluation IDs do not match cohort rows')
    equal(cp.get('core_ids', cp.get('core_train_ids')), ids[core], 'Core IDs do not match cohort rows')
    frozen = partition['partitions'][fold]
    require(set(core.tolist()).issubset(frozen['train']) and set(evaluation.tolist()).issubset(frozen['test']),
            'Checkpoint is outside the effective partition')
    if assignment is not None:
        require(set(assignment.tolist()) == set(range(6)), 'Incomplete six-fold OOF assignment')
        for k in range(6):
            require(set(core[assignment == k].tolist()).issubset(frozen['inner'][k][1]),
                    'Checkpoint inner assignments disagree with fixed partitions')


@dataclass
class FoldPrediction:
    fold: int
    rows: np.ndarray
    ids: np.ndarray
    y: np.ndarray
    pred: np.ndarray
    evaluation_label: str = 'L1'


def pool_folds(folds, partition=None):
    require(len(folds) == 7 and {f.fold for f in folds} == set(range(7)), 'Seven unique outer folds required')
    rows, ids, truth, prediction, assignment = [], [], [], [], []
    for fold in folds:
        require(fold.evaluation_label == 'L1', 'All contrasts require L1 evaluation labels')
        n = len(fold.rows)
        require(n > 0 and all(np.asarray(v).shape == (n,) for v in (fold.ids, fold.y, fold.pred)), 'Invalid fold vectors')
        require(np.issubdtype(fold.rows.dtype, np.integer), 'Noninteger evaluation rows')
        if partition is not None:
            ids_all = np.asarray(partition['ids'], str)
            require(np.all((fold.rows >= 0) & (fold.rows < len(ids_all))), 'Out-of-bounds evaluation rows')
            equal(fold.ids, ids_all[fold.rows], 'Weight-cohort ID order mismatch')
            test_rows = partition['partitions'][fold.fold]['test']
            require(set(fold.rows.tolist()).issubset(test_rows), 'Rows assigned to wrong outer test fold')
        rows.extend(fold.rows.tolist()); ids.extend(fold.ids.tolist())
        truth.extend(fold.y.tolist()); prediction.extend(fold.pred.tolist())
        assignment.extend([fold.fold]*n)
    require(len(set(rows)) == len(rows) and len(set(ids)) == len(ids), 'Repeated pooled evaluation sample')
    order = np.argsort(rows)
    return dict(rows=np.asarray(rows, int)[order], ids=np.asarray(ids, str)[order],
                y=np.asarray(truth, float)[order], pred=np.asarray(prediction, float)[order],
                fold=np.asarray(assignment, int)[order])


def score_tests(tests, pooled, weights, *, primary=True, label_state='final'):
    if primary:
        require(Counter(t['family'] for t in tests) == FAMILY_SIZES, 'Incomplete primary family; no partial Holm results')
    require(label_state in ('final', 'permuted', 'synthetic'), 'Unspecified label state')
    # Validate every comparison before computing the first metric.
    pairs = []
    for test in tests:
        arm_a, _ = resolve_arm(test, 'A'); arm_b, _ = resolve_arm(test, 'B')
        require(arm_a in pooled and arm_b in pooled, 'Missing primary arm')
        a, b = pooled[arm_a], pooled[arm_b]
        for key in ('rows', 'ids', 'y', 'fold'):
            equal(a[key], b[key], 'Paired arm mismatch: ' + key)
        require(np.isfinite(a['y']).all() and np.isfinite(a['pred']).all() and np.isfinite(b['pred']).all(), 'Nonfinite paired data')
        require(len(weights[test['tissue']]) == 10000, 'Protocol requires B=10000')
        pairs.append((a, b))
    # L2 training arms must share exact outer L1 evaluation truth with the L1 arms.
    truth_by_dataset = {}
    for arm, values in pooled.items():
        key = arm[:3]
        if key in truth_by_dataset:
            for field in ('rows', 'ids', 'y', 'fold'):
                equal(values[field], truth_by_dataset[key][field], 'L1/L2 evaluation mismatch: '+field)
        else:
            truth_by_dataset[key] = values
    contrasts = []
    for index, (test, (a, b)) in enumerate(zip(tests, pairs)):
        values = paired_contrast(a['y'], a['pred'], b['pred'], weights[test['tissue']], a['rows'])
        contrasts.append(dict(test_index=index, **test, evaluation_label='L1', label_state=label_state, **values))
    groups = defaultdict(list)
    for row in contrasts:
        groups[row['family']].append(row)
    for group in groups.values():
        for row, adjusted in zip(group, holm([r['p'] for r in group])):
            row['p_holm'] = float(adjusted)
            row['verdict'] = verdict(row)
    metrics = []
    for arm, values in sorted(pooled.items()):
        metrics.append(dict(zip(('tissue', 'target', 'scheme', 'label', 'model'), arm),
                            n=len(values['y']), R2=pooled_r2(values['y'], values['pred']),
                            evaluation_label='L1', label_state=label_state))
    return contrasts, metrics


def load_inputs(directory):
    directory = Path(directory)
    manifest = read_json(directory/'input_manifest.json')
    for relative, expected in manifest['files'].items():
        require(file_digest(directory/relative_path(relative)) == expected,
                'Prepared input changed: '+relative)
    require(file_digest(directory/'protocol_step12.json') == PROTOCOL_SHA, 'Protocol SHA256 mismatch')
    protocol = read_json(directory/'protocol_step12.json')
    inventory = Inventory(read_json(directory/'job_inventory.json'))
    weights, partitions = {}, {}
    for tissue, n in (('leaf', 390), ('kernel', 1327)):
        path = directory/f'bootstrap_weights_{tissue}.npy'
        require(file_digest(path) == WEIGHT_SHA[tissue], 'Fixed bootstrap SHA256 mismatch')
        weights[tissue] = np.load(path, mmap_mode='r', allow_pickle=False)
        require(weights[tissue].shape == (10000, n), 'Unexpected bootstrap dimensions')
        for scheme in ('random', 'genetic'):
            part = read_json(directory/f'partitions_{tissue}_{scheme}.json')
            require(len(part['ids']) == n and len(part['partitions']) == 7, 'Unexpected partition dimensions')
            require(part['ids'] == read_json(directory/f'cohort_ids_{tissue}.json'),
                    'Bootstrap column order differs from fixed cohort IDs')
            partitions[tissue, scheme] = part
    return protocol, inventory, weights, partitions


def required_jobs(protocol, inventory):
    jobs = {}
    arms = set(resolve_arm(t, s)[0] for t in protocol['primary_tests'] for s in ('A', 'B'))
    for arm in sorted(arms):
        for fold in range(7):
            job = inventory.find(arm, fold)
            jobs[job['key']] = job
            if arm[4].startswith('Stack12'):
                for name in component_pool(arm[4]):
                    component = inventory.component(arm, fold, name)
                    jobs[component['key']] = component
    return arms, list(jobs.values())


def reconstruct_primary(protocol, inventory, reader, partitions, progress=print):
    arms, jobs = required_jobs(protocol, inventory)
    reader.preflight(jobs)  # fails closed before any scientific result on incomplete runs
    collected = {arm: [] for arm in arms}
    audits = []
    contexts = sorted(set(arm[:4] for arm in arms))
    for context_index, context in enumerate(contexts):
        relevant = sorted(arm for arm in arms if arm[:4] == context)
        for fold in range(7):
            post_jobs = {unit_path(inventory.find(arm, fold)): inventory.find(arm, fold) for arm in relevant}
            component_jobs = {}
            for arm in relevant:
                if arm[4].startswith('Stack12'):
                    for name in component_pool(arm[4]):
                        job = inventory.component(arm, fold, name)
                        component_jobs[unit_path(job)] = job
            loaded = reader.load(list(post_jobs.values())+list(component_jobs.values()))
            for arm in relevant:
                job = inventory.find(arm, fold)
                root = unit_path(job)
                cp, record = loaded[root], reader.metadata[root]
                validate_geometry(cp, partitions[arm[0], arm[2]], fold)
                require(arm[4] in record['models'], 'Postprocess model missing: '+arm[4])
                meta = record['models'][arm[4]]
                stored = cp[meta['prefix']+'_pred']
                prediction = stored
                if arm[4].startswith('Stack12'):
                    pool = component_pool(arm[4])
                    require(sorted(meta['candidate_pool']) == pool, 'Stored candidate pool is incomplete or changed')
                    comp_jobs = [inventory.component(arm, fold, name) for name in pool]
                    components, truth, assignment = project_components(loaded, comp_jobs, cp, arm[1])
                    validate_geometry(cp, partitions[arm[0], arm[2]], fold, assignment)
                    require(not set(cp['eval_ids'].tolist()) & set(cp['core_ids'].tolist()), 'Outer/core leakage')
                    reconstructed = stack12(components, truth, assignment)
                    difference = float(np.max(np.abs(stored-prediction)))
                    oof_difference = float(np.max(np.abs(cp[meta['prefix']+'_oof']-reconstructed.oof)))
                    selected_match = sorted(meta['selected_components']) == list(reconstructed.selected)
                    audits.append(dict(tissue=arm[0], target=arm[1], scheme=arm[2], labels=arm[3], model=arm[4],
                        outer_fold=fold, max_abs_pred_difference=difference, max_abs_oof_difference=oof_difference,
                        selected_match=selected_match, selected_components=';'.join(reconstructed.selected),
                        method=reconstructed.method, penalty=reconstructed.penalty,
                        passed=difference <= 1e-9 and oof_difference <= 1e-9 and selected_match))
                collected[arm].append(FoldPrediction(fold, cp['eval_rows'], cp['eval_ids'], cp['y_eval'], prediction))
        progress(f'Collected and reconstructed context {context_index+1}/{len(contexts)} (no metrics printed)', flush=True)
    pooled = {arm: pool_folds(folds, partitions[arm[0], arm[2]]) for arm, folds in collected.items()}
    return pooled, audits


def read_csv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def compare_official(contrasts, metrics, official_contrasts, official_metrics, tolerance=1e-9):
    issues, maxima = [], {}
    def key_contrast(row):
        return tuple(row[name] for name in ('family', 'tissue', 'target', 'scheme', 'arm_A', 'arm_B', 'train_labels'))
    expected = {key_contrast(row): row for row in official_contrasts}
    require(len(expected) == len(official_contrasts) == 50, 'Official primary contrasts must contain 50 unique rows')
    require(set(expected) == set(map(key_contrast, contrasts)), 'Official contrast identities differ')
    for row in contrasts:
        ref = expected[key_contrast(row)]
        for field in ('R2_A', 'R2_B', 'dR2', 'dR2_lo', 'dR2_hi'):
            delta = abs(row[field]-float(ref[field]))
            maxima[field] = max(maxima.get(field, 0.0), delta)
            if not np.isfinite(delta) or delta > tolerance:
                issues.append(dict(test_index=row['test_index'], field=field, difference=delta))
        for field in ('p', 'p_holm'):
            if row[field] != float(ref[field]):
                issues.append(dict(test_index=row['test_index'], field=field, exact_match=False))
        for field in ('verdict', 'evaluation_label'):
            if row[field] != ref[field]:
                issues.append(dict(test_index=row['test_index'], field=field, exact_match=False))
        if row['n'] != int(ref['n']):
            issues.append(dict(test_index=row['test_index'], field='n', exact_match=False))
    names = ('tissue', 'target', 'scheme', 'label', 'model')
    official = {tuple(row[n] for n in names): row for row in official_metrics}
    require(len(official) == len(official_metrics), 'Duplicate official metric identity')
    for row in metrics:
        key = tuple(row[n] for n in names)
        require(key in official, 'Missing official arm metric')
        delta = abs(row['R2']-float(official[key]['R2']))
        maxima['metrics_R2'] = max(maxima.get('metrics_R2', 0.0), delta)
        if not np.isfinite(delta) or delta > tolerance or row['n'] != int(official[key]['n']):
            issues.append(dict(arm=list(key), field='R2_or_n', difference=delta))
    return dict(passed=not issues, compared_primary_tests=50, compared_arm_metrics=len(metrics),
                tolerance=tolerance, p_equality='exact', maximum_absolute_differences=maxima, issues=issues)


def verify_official_provenance(sources):
    entries = sources['frozen_inputs'].values()
    observed = defaultdict(set)
    for item in entries:
        name = item['path'].replace('\\', '/').rsplit('/', 1)[-1]
        observed[name].add(item['sha256'])
    for tissue, expected in WEIGHT_SHA.items():
        require(observed[f'bootstrap_weights_{tissue}.npy'] == {expected},
                'Official bootstrap weights differ or lack provenance: '+tissue)
    require(observed['protocol_step12.json'] == {PROTOCOL_SHA}, 'Official protocol provenance differs')
    return dict(protocol_sha256=PROTOCOL_SHA, bootstrap_sha256=WEIGHT_SHA)


def peak_memory_mb():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = ctypes.WinDLL('psapi').GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        query.restype = wintypes.BOOL
        if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 1024**2
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('map', 'dry-run', 'final'), default='map')
    parser.add_argument('--inputs', type=Path, default=REPORT/'inputs')
    parser.add_argument('--out', type=Path, default=REPORT)
    parser.add_argument('--source-root', default=REMOTE)
    parser.add_argument('--ssh-host', default='compute-host')
    parser.add_argument('--local-source', action='store_true')
    args = parser.parse_args(argv)
    safe_output(args.out)
    protocol, inventory, weights, partitions = load_inputs(args.inputs)
    snapshot = read_json(args.inputs/'completion_paths_snapshot.json') if (args.inputs/'completion_paths_snapshot.json').exists() else []
    write_csv(args.out/'arm_unit_map.csv', arm_map(protocol, inventory, snapshot))
    if args.mode == 'map':
        print('Mapped 50 primary tests, 100 arms, 700 fold rows; no labels or metrics evaluated.')
        return 0
    started = time.perf_counter()
    if args.mode == 'dry-run':
        # The data preparation script is separate; it is also independently authored.
        from dryrun_prepare import run_permuted
        summary = run_permuted(args.inputs, args.out, inventory, weights, partitions)
    else:
        destination = safe_output(args.out/'final')
        require(not destination.exists(), 'Final output exists; choose a fresh --out directory')
        source = Files(args.source_root, None if args.local_source else args.ssh_host)
        # Read script bytes solely for hash checks; never compile/import/copy them.
        frozen_hashes = read_json(args.inputs/'runtime_source_hashes.json')
        source_paths = ['releases/runtime_v3/scripts/'+name for name in frozen_hashes]
        actual = source.read_many(source_paths)
        require(all(digest(actual['releases/runtime_v3/scripts/'+name]) == expected
                    for name, expected in frozen_hashes.items()), 'Runtime source changed since preparation')
        reader = UnitReader(source, source_hashes=frozen_hashes)
        recomputation_complete = False
        try:
            pooled, audit = reconstruct_primary(protocol, inventory, reader, partitions)
            contrasts, metrics = score_tests(protocol['primary_tests'], pooled, weights)
            write_csv(destination/'contrasts.csv', contrasts)
            write_csv(destination/'metrics_all.csv', metrics)
            write_csv(destination/'stack_verification.csv', audit)
            recomputation_complete = True
            official = source.read_many(['stats/contrasts.csv', 'stats/metrics_all.csv', 'stats/statistics_sources.json'])
            official_provenance = verify_official_provenance(json.loads(official['stats/statistics_sources.json']))
            comparison = compare_official(contrasts, metrics, read_csv(official['stats/contrasts.csv']),
                                         read_csv(official['stats/metrics_all.csv']))
            comparison['stack_verification_passed'] = all(row['passed'] for row in audit)
            comparison['passed'] &= comparison['stack_verification_passed']
            comparison['official_provenance'] = official_provenance
            comparison['official_output_sha256'] = {name: digest(raw) for name, raw in official.items()}
            write_json(destination/'comparison.json', comparison)
            summary = dict(status='passed' if comparison['passed'] else 'mismatch', label_state='final',
                           primary_tests=50, stack_checks=len(audit), source_bytes=source.transferred,
                           sources=reader.manifest, weight_sha256=WEIGHT_SHA, protocol_sha256=PROTOCOL_SHA)
        except (ValueError, FileNotFoundError) as error:
            write_json(destination/'status.json', dict(status='incomplete_or_invalid', error=str(error),
                recomputation_complete=recomputation_complete,
                completed_primary_tests=50 if recomputation_complete else 0,
                comparison_complete=False, note='No partial-family inference is authorized.'))
            print('Final audit incomplete or invalid; see final/status.json.')
            return 2
    summary.update(elapsed_seconds=time.perf_counter()-started, peak_working_set_mb=peak_memory_mb(),
                   threadpools=threadpool_info(), utc=datetime.now(timezone.utc).isoformat())
    write_json(args.out/('dryrun_status.json' if args.mode == 'dry-run' else 'final/status.json'), summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('sources', 'threadpools')}, ensure_ascii=True))
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        raise SystemExit(main())
