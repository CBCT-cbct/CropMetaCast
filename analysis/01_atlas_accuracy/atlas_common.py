"""Portable runtime and dataset bindings; locked numeric definitions reused."""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'
VENDOR = OUT / 'vendor'
DATASETS = ('CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'Rice210', 'UNPUB',
            'Canola_RIPR', 'AMP_kernel')
NEW_DATASETS = ('Canola_RIPR', 'AMP_kernel')
NOTICE = 'Contains unpublished data, for internal research group use only'
SEED = 20261112

for folder in ('tmp', 'setup', 'tables', 'audit', 'logs', 'gates', 'figures'):
    (OUT / folder).mkdir(parents=True, exist_ok=True)
os.environ['TMP'] = os.environ['TEMP'] = str(OUT / 'tmp')
os.environ['TMPDIR'] = str(OUT / 'tmp')
os.environ['MPLCONFIGDIR'] = str(OUT / 'tmp/matplotlib')
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'


def cap_self():
    """Linux resources are imposed by the lane; light PC imports stay below normal."""
    if os.name != 'nt':
        return None
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        raise RuntimeError('Cannot impose below-normal PC priority')
    return None


_job_handle = cap_self()
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
_thread_limit = threadpool_limits(1)
sys.path.insert(0, str(VENDOR))
from atlas_vendor import rc, rl, r4, TrainingGRM
rc.DS_ID.update(Canola_RIPR=5, AMP_kernel=6)


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, set): return [clean(v) for v in sorted(x)]
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, Path): return str(x)
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(clean(x), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    t.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def progress(stage, **counts):
    # Workers write distinct progress files; the controller alone owns status.json.
    p = OUT / 'logs' / f'progress_{stage}_{os.getpid()}.json'
    write(p, dict(stage=stage, updated_at=now(), pid=os.getpid(), counts=counts))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def extract(path, names, namespace):
    """Execute selected AST definitions unchanged, omitting source side effects."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def parts_arrays(parts):
    return {s: [dict(outer=p.get('outer', i), train=np.asarray(p['train'], int),
                    test=np.asarray(p['test'], int), inner=[(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']])
                for i, p in enumerate(ps)] for s, ps in parts.items()}


def input_path(value, folder=None):
    p = Path(value)
    if p.is_absolute():
        return p
    candidates = [(folder / p) if folder is not None else ROOT / p, ROOT / p]
    for candidate in candidates:
        if candidate.is_file(): return candidate
    raise FileNotFoundError(f'No copied input for {value!r}; checked {candidates}')


def load(ds):
    folder = OUT / 'setup' / ds
    meta = read(folder / 'metadata.json')
    D = dict(meta)
    D['name'] = ds
    for name in ('Y', 'X', 'K', 'order', 'C', 'G'):
        p = folder / (name + '.npy')
        if p.exists(): D[name] = np.load(p, mmap_mode='r', allow_pickle=False)
    D['parts'] = parts_arrays(read(folder / 'design.json')['partitions'])
    return D
