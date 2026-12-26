"""Portable AG bindings to byte-preserved fixed atlas model definitions."""
from __future__ import annotations
import ast
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'
sys.path.insert(0, str(OUT / 'vendor'))
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
_threads = threadpool_limits(1)
from atlas_vendor import rc, rl, r4, TrainingGRM as OriginalTrainingGRM

PUBLIC = ('CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'Rice210', 'Canola_RIPR', 'AMP_kernel')
T_DATASETS = tuple(d for d in PUBLIC if d != 'CUBIC_kernel')
PRIMARY_A = ('CUBIC_leaf', 'Rice210', 'Canola_RIPR')
SEED = 20261115

def now():
    return datetime.now(timezone.utc).isoformat()

def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, Path): return str(v)
    if isinstance(v, float) and not np.isfinite(v): return None
    return v

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.partial')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)

def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + f'.{os.getpid()}.partial.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def verify_execution_freeze():
    """Verify portable execution/source hashes before any numerical worker runs.

    Execution-freeze keys are workspace-root-relative POSIX paths, including
    their ``out/`` prefix.  Absolute historical PC paths in the earlier binding
    freeze are used only to identify their matching portable source copies.
    """
    frozen = read(OUT / 'execution_freeze.json')
    if frozen.get('status') != 'FROZEN':
        raise RuntimeError('AG execution lock is not FROZEN')
    entries = {}
    for category in ('scripts', 'source_files'):
        records = frozen.get(category, {})
        if not isinstance(records, dict):
            raise RuntimeError('Execution freeze requires path-to-sha dictionaries: ' + category)
        for value, expected in records.items():
            portable = str(value).replace('\\', '/')
            rel = PurePosixPath(portable)
            if rel.is_absolute() or '..' in rel.parts or ':' in portable or not portable.startswith('out/'):
                raise RuntimeError('Execution-freeze path is not root-relative: ' + portable)
            expected = expected['sha256'] if isinstance(expected, dict) else expected
            if portable in entries and entries[portable] != expected:
                raise RuntimeError('Conflicting locked hash: ' + portable)
            entries[portable] = expected
    required = {'out/scripts/' + name for name in
                ('troles_controller.py', 'troles_runtime.py', 'troles_decomposition.py',
                 'troles_ab.py', 'troles_dg.py', 'troles_cef.py', 'troles_amp.py', 'troles_reporting.py')}
    required |= {'out/source/atlas_models.py', 'out/source/atlas_properties.py',
                 'out/source/atlas_biology.py', 'out/source/atlas_feature_adapters.py',
                 'out/source/atlas_ext_runtime_entry.py', 'out/source/cubic_core.py',
                 'out/vendor/atlas_vendor.py'}
    required |= {path.relative_to(ROOT).as_posix()
                 for folder in (OUT / 'source', OUT / 'vendor')
                 for path in folder.rglob('*.py')}
    missing = required - set(entries)
    if missing:
        raise RuntimeError('Execution freeze omits required code: ' + ', '.join(sorted(missing)))
    for relative, expected in entries.items():
        path = ROOT / relative
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError('AG locked-code hash mismatch: ' + relative)
    # The original binding freeze independently fixes model-source identities.
    binding = read(OUT / 'freeze_record.json')
    inherited = {}
    for source in binding['model_sources_read_only']:
        historical = source['path'].replace('\\', '/')
        name = historical.rsplit('/', 1)[-1]
        if '/atlas/' in historical and name in ('atlas_models.py', 'atlas_properties.py', 'atlas_biology.py'):
            inherited['out/source/' + name] = source['sha256']
        if '/atlas_ext/' in historical and name in ('atlas_feature_adapters.py', 'atlas_ext_runtime_entry.py'):
            inherited['out/source/' + name] = source['sha256']
    if 'out/source/atlas_models.py' not in inherited:
        raise RuntimeError('Original locked atlas model-source hash is unavailable')
    for relative, expected in inherited.items():
        if entries.get(relative) != expected:
            raise RuntimeError('Execution source differs from the binding original: ' + relative)
    for document in binding['binding_documents']:
        path = ROOT / document['copy'].replace('\\', '/')
        if sha(path) != document['sha256']:
            raise RuntimeError('Binding document copy changed: ' + str(path))
    result = dict(status='PASS', verified_at=now(), pid=os.getpid(),
                  execution_freeze_sha256=sha(OUT / 'execution_freeze.json'),
                  code_files_verified=len(entries), inherited_model_sources_verified=len(inherited),
                  binding_documents_verified=len(binding['binding_documents']))
    write(OUT / f'audit/execution_verification/{os.getpid()}.json', result)
    return result

def bind(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

_order = bind(OUT / 'source/cubic_core.py', ['order_basis', 'order_residual_labels'], dict(np=np))
r4.cc.order_residual_labels = _order['order_residual_labels']
_old_features = bind(OUT / 'source/atlas_biology.py', ['feature_state'], dict(np=np, rc=rc))['feature_state']
_new_features = bind(OUT / 'source/atlas_feature_adapters.py', ['feature_state', 'feature_values'], dict(np=np, rc=rc, r4=r4))
labels = bind(OUT / 'source/atlas_properties.py', ['labels'], dict(np=np, r4=r4, rc=rc))['labels']
_model = bind(OUT / 'source/atlas_models.py', ['FastRidge', 'KernelRidge', 'tune_predict'], dict(np=np, r4=r4, rc=rc, rl=rl, eigh=eigh))
model = SimpleNamespace(**{k: _model[k] for k in ('FastRidge', 'KernelRidge', 'tune_predict')})
FastRidge = model.FastRidge
_canola = bind(OUT / 'source/atlas_ext_runtime_entry.py', ['CanolaTrainingGRM'],
    dict(np=np, OriginalTrainingGRM=OriginalTrainingGRM, hashlib=hashlib, OUT=OUT, write=write))
CanolaTrainingGRM = _canola['CanolaTrainingGRM']

def require_node():
    if os.name == 'nt' or not os.environ.get('PBS_JOBID'):
        raise RuntimeError('Numerical AG work is authorized only in the node003 ag PBS lane')

def load(ds):
    assert ds in PUBLIC
    folder = OUT / 'setup' / ds
    D = read(folder / 'metadata.json')
    D['name'] = ds
    for name in ('Y', 'X', 'K', 'order', 'C', 'G'):
        p = folder / (name + '.npy')
        if p.is_file(): D[name] = np.load(p, mmap_mode='r', allow_pickle=False)
    design = read(folder / 'design.json')
    D['parts'] = {s: [dict(outer=p.get('outer', f), train=np.asarray(p['train'], int),
        test=np.asarray(p['test'], int), inner=[(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']])
        for f, p in enumerate(ps)] for s, ps in design['partitions'].items()}
    seeds = read(OUT / 'reference/atlas_seeds.json')
    D['atlas_seed'] = int(design.get('partition_seed', seeds[ds]))
    return D

def regenerate_inner(rows, seed):
    rows = np.asarray(rows, int)
    return [(rows[p['train']], rows[p['test']]) for p in rc.make_partitions(len(rows), int(seed), n_outer=3, n_inner=3)]

def feature_state(D, rows):
    if D['name'] == 'CUBIC_leaf':
        tr = r4.cc.FeatureTransform('T').fit(D['X'][rows])
        return dict(mean=tr.mean, scale=tr.scale, keep=tr.keep)
    if D['name'] in ('Canola_RIPR', 'AMP_kernel'):
        return _new_features['feature_state'](D['X'][rows], D['x_kind'])
    return _old_features(D['X'][rows], D['x_kind'])

def feature_values(D, rows, columns):
    x = np.asarray(D['X'][np.ix_(rows, columns)], float)
    return np.log2(x + 1) if D['x_kind'] == 'amp_fpkm' else x

def native_features(D, a, b):
    st = feature_state(D, a)
    cols = np.flatnonzero(st['keep'])
    mu, sd = st['mean'][cols], st['scale'][cols]
    def apply(rows):
        x = feature_values(D, rows, cols)
        return (np.where(np.isfinite(x), x, mu) - mu) / sd
    return apply(a), apply(b)

class Genetics:
    def __init__(self, D):
        self.D, self.cache = D, OrderedDict()
        self.raw, self.grows, self.train_grm = None, None, None
        if D['name'] == 'Canola_RIPR':
            self.raw = D['G']
            self.grows = np.arange(D['n'])
            self.train_grm = CanolaTrainingGRM(self.raw, max_cache=24)
        elif D['name'].startswith('CUBIC'):
            self.raw = np.load(OUT / 'inputs/genotypes_CUBIC.npy', mmap_mode='r', allow_pickle=False)
            self.grows = np.asarray(read(OUT / 'setup' / D['name'] / 'genotype_rows.json')['rows'], int)
    def eigen(self, rows):
        rows = np.asarray(rows, int)
        if self.train_grm is not None:
            eig = self.train_grm.reml(rows)
            return eig, self.train_grm.active
        key = rows.tobytes()
        if key not in self.cache:
            if len(self.cache) >= 32: self.cache.popitem(last=False)
            self.cache[key] = rc.REMLX(self.D['K'][np.ix_(rows, rows)])
        return self.cache[key], self.D['K']
    def fit(self, rows, y, ev):
        eig, K = self.eigen(rows)
        fit = eig.fit(y, np.ones((len(rows), 1)))
        return fit['beta'][0] + K[np.ix_(ev, rows)] @ fit['alpha'], fit, eig

_shared_genetics = {}
def shared_genetics(D):
    key = (D['name'], id(D['K']))
    if key not in _shared_genetics:
        if len(_shared_genetics) >= 2: _shared_genetics.clear()
        _shared_genetics[key] = Genetics(D)
    return _shared_genetics[key]

def metrics(y, pred):
    mask = np.isfinite(y) & np.isfinite(pred)
    y, pred = np.asarray(y)[mask], np.asarray(pred)[mask]
    if len(y) < 50 or not y.std() > 0 or not pred.std() > 1e-12:
        return dict(R2=np.nan, r=np.nan, n=len(y), status='not evaluable')
    return dict(R2=rc.r2(y, pred), r=float(np.corrcoef(y, pred)[0, 1]), n=len(y), status='OK')

def native_kernels(D, p, tag, fold):
    result = []
    for level, (a, b) in enumerate(p['inner'] + [(p['train'], p['test'])]):
        membership = hashlib.sha256(np.r_[a, -1, b].astype('<i8').tobytes()).hexdigest()
        path = OUT / 'checkpoints/T_features' / D['name'] / tag / f'{fold}_{level}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                assert str(z['fingerprint']) == membership
                result.append((z['k'].copy(), z['c'].copy()))
        else:
            Xa, Xb = native_features(D, a, b)
            k, c = rc.block_kernel(Xa, Xb)
            save(path, k=k, c=c, fingerprint=np.asarray(membership))
            result.append((k, c))
    return result

class FoldFit:
    """Unchanged atlas tuning/G/stack algebra over precomputed feature kernels."""
    def __init__(self, D, p, kernels):
        self.D, self.p, self.kernels = D, p, kernels
        self.levels = p['inner'] + [(p['train'], p['test'])]
        self.G, self.cache = shared_genetics(D), OrderedDict()
    def factory(self, arm, li, mask):
        key = (arm, li, mask.tobytes())
        if key not in self.cache:
            if len(self.cache) >= 100: self.cache.popitem(last=False)
            self.cache[key] = model.KernelRidge(*self.kernels[arm][li], mask)
        return self.cache[key]
    def fit(self, Dlabel, j, arms):
        lf = labels(Dlabel, j)
        tr, te = self.p['train'], self.p['test']
        ytr, yte = lf(tr, te)
        out, info = dict(y=yte), {}
        rG = None
        if 'G' in arms or 'GT' in arms:
            mask = np.isfinite(ytr)
            pred, fit, eig = self.G.fit(tr[mask], ytr[mask], te)
            out['G'] = pred
            if 'GT' in arms:
                pos = {int(row): i for i, row in enumerate(tr)}
                oof = np.full(len(tr), np.nan)
                for a, b in self.levels[:-1]:
                    ya, yb = lf(a, b)
                    ma = np.isfinite(ya)
                    oof[[pos[int(row)] for row in b]] = self.G.fit(a[ma], ya[ma], b)[0]
                rG = dict(pred=pred, oof=oof, ytr=ytr)
        for arm in arms:
            if arm in ('G', 'GT'): continue
            res = model.tune_predict(self.D, self.levels, lf,
                lambda li, m, arm=arm: self.factory(arm, li, m), want_oof=(arm == 'T' and 'GT' in arms))
            out[arm], info[arm] = res['pred'], res['info']
            if arm == 'T' and 'GT' in arms: out['GT'], info['GT'] = rl.stack(res, rG)
        assert 'GT' not in arms or 'GT' in out
        return out, info

def matched_B(ds):
    D = load(ds)
    if ds == 'CUBIC_leaf':
        kernel = load('CUBIC_kernel')
        idx = {line: i for i, line in enumerate(kernel['ids'])}
        leafrows = np.array([i for i, line in enumerate(D['ids']) if line in idx], int)
        kernelrows = np.array([idx[D['ids'][i]] for i in leafrows], int)
        assert len(leafrows) == 369
        maprow = {int(old): new for new, old in enumerate(leafrows)}
        def restrict(rows): return np.asarray([maprow[int(i)] for i in rows if int(i) in maprow], int)
        newparts = []
        for p in D['parts']['random']:
            tr, te = restrict(p['train']), restrict(p['test'])
            newparts.append(dict(train=tr, test=te, inner=regenerate_inner(tr, D['atlas_seed'])))
        same = dict(D, n=len(leafrows), ids=[D['ids'][i] for i in leafrows],
            X=D['X'][leafrows], Y=D['Y'][leafrows], order=D['order'][leafrows],
            K=D['K'][np.ix_(leafrows, leafrows)], parts={'random': newparts}, source_rows=leafrows)
        other = dict(same, Y=kernel['Y'][kernelrows], order=kernel['order'][kernelrows],
            targets=kernel['targets'], compounds=kernel['compounds'])
    else:
        assert ds == 'Canola_RIPR'
        same = D
        raw = pd.read_csv(OUT / 'inputs/canola_root_mean_native.csv', dtype={'accession_id': str})
        # The author conversion preserves target order and accession identifiers.
        idcol = 'accession_id'
        raw[idcol] = raw[idcol].astype(str)
        aligned = raw.set_index(idcol).loc[list(map(str, D['ids']))]
        assert list(aligned.columns) == D['compounds'], 'Locked root compound order mismatch'
        targetcols = D['compounds']
        other = dict(D, Y=aligned[targetcols].to_numpy(float))
    write(OUT / 'audit/B_matched_design' / (ds + '.json'),
        dict(dataset=ds, ids=same['ids'], atlas_seed=D['atlas_seed'],
             partitions=[dict(train=p['train'], test=p['test'], inner=p['inner']) for p in same['parts']['random']],
             leaf_K_and_leaf_T=True, same_targets=same['targets'], other_targets=other['targets']))
    return same, other

def synthetic_selfcheck():
    """Node-only wrapper/unchanged-model equivalence, using generated arrays."""
    require_node()
    rng = np.random.default_rng(SEED)
    n = 67
    X = np.log1p(np.abs(rng.normal(size=(n, 23))))
    X[:, 0] = 1.
    X[0, 2] = np.nan
    Z = rng.normal(size=(n, 17))
    K = Z @ Z.T / Z.shape[1]
    Y = np.column_stack([X[:, 4] + .2 * Z[:, 0] + rng.normal(size=n),
                         X[:, 5] + rng.normal(size=n)])
    Y[[1, 9, 15], 1] = np.nan
    p = rc.make_partitions(n, SEED, n_outer=5, n_inner=3)[0]
    D = dict(name='Rice210', n=n, X=X, K=K, Y=Y, x_kind='array',
             targets=['synthetic_0', 'synthetic_1'])
    levels = p['inner'] + [(p['train'], p['test'])]
    kernels, direct_matrices = [], []
    for a, b in levels:
        A, B = native_features(D, a, b)
        st = rc.feature_fit(X[a], 'array')
        if not np.allclose(A, rc.feature_apply(X[a], st), atol=1e-12, rtol=1e-12):
            raise AssertionError('Native training feature adapter differs from locked preprocessing')
        if not np.allclose(B, rc.feature_apply(X[b], st), atol=1e-12, rtol=1e-12):
            raise AssertionError('Native test feature adapter differs from locked preprocessing')
        kernels.append(rc.block_kernel(A, B))
        direct_matrices.append((A, B))
    engine = FoldFit(D, p, dict(T=kernels))
    tr, te = p['train'], p['test']
    maximum_error = 0.
    for j in range(Y.shape[1]):
        output, info = engine.fit(D, j, ('G', 'T', 'GT'))
        lf = labels(D, j)
        ytr, yte = lf(tr, te)
        mask = np.isfinite(ytr)
        eig = rc.REMLX(K[np.ix_(tr[mask], tr[mask])])
        fit = eig.fit(ytr[mask], np.ones((mask.sum(), 1)))
        gpred = fit['beta'][0] + K[np.ix_(te, tr[mask])] @ fit['alpha']
        oof = np.full(len(tr), np.nan)
        position = {int(row): i for i, row in enumerate(tr)}
        for a, b in levels[:-1]:
            ya, _ = lf(a, b)
            ma = np.isfinite(ya)
            reml = rc.REMLX(K[np.ix_(a[ma], a[ma])])
            fitted = reml.fit(ya[ma], np.ones((ma.sum(), 1)))
            values = fitted['beta'][0] + K[np.ix_(b, a[ma])] @ fitted['alpha']
            oof[[position[int(row)] for row in b]] = values
        direct_T = model.tune_predict(D, levels, lf,
            lambda li, m: model.KernelRidge(*kernels[li], m), True)
        direct_GT, _ = rl.stack(direct_T, dict(pred=gpred, oof=oof, ytr=ytr))
        expected = dict(G=gpred, T=direct_T['pred'], GT=direct_GT, y=yte)
        for arm, reference in expected.items():
            if not np.allclose(output[arm], reference, atol=1e-10, rtol=1e-9, equal_nan=True):
                raise AssertionError('FoldFit differs from locked atlas algebra: ' + arm)
            error = np.abs(output[arm] - reference)
            if np.isfinite(error).any(): maximum_error = max(maximum_error, float(np.nanmax(error)))
        altered = Y.copy()
        altered[te] += 1000.
        alternate, _ = engine.fit(dict(D, Y=altered), j, ('G', 'T', 'GT'))
        for arm in ('G', 'T', 'GT'):
            if not np.allclose(output[arm], alternate[arm], atol=1e-12, rtol=1e-12):
                raise AssertionError('Outer test labels affect learned predictions: ' + arm)
        A, B = direct_matrices[-1]
        fractions = np.asarray([1e-7, .01, 1000.])
        primal = model.FastRidge(A, B, mask).path(ytr[mask], fractions)
        dual = model.KernelRidge(*kernels[-1], mask).path(ytr[mask], fractions)
        if not np.allclose(primal, dual, atol=1e-7, rtol=1e-7):
            raise AssertionError('Locked primal/dual ridge algebra differs')
    # Check the training-only CUBIC label cleaner without loading a real cohort.
    cubic = dict(name='CUBIC_leaf', Y=Y, order=np.linspace(0, 1, n))
    before = labels(cubic, 0)(tr, te)[0]
    changed = Y.copy()
    changed[te, 0] += 5000.
    after = labels(dict(cubic, Y=changed), 0)(tr, te)[0]
    if not np.allclose(before, after, atol=1e-12, rtol=1e-12):
        raise AssertionError('CUBIC test labels affect training-only cleaning')
    result = dict(status='PASS', synthetic_only=True, n=n, targets=Y.shape[1],
                  native_preprocessing=True, frozen_T_G_GT_equivalence=True,
                  missing_labels_not_imputed=True, outer_label_leakage_check=True,
                  primal_dual_ridge_equivalence=True, training_only_CUBIC_cleaning=True,
                  max_prediction_abs_error=maximum_error)
    write(OUT / 'audit/runtime_synthetic_equivalence.json', result)
    _shared_genetics.clear()
    return result
