"""Local-only R24 utilities. No source output directories are written."""
from __future__ import annotations
import ast
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'
MZ = Path(r'maize_project')
R17 = MZ / 'reports/step17_20261104/replication'
R10 = MZ / 'reports/step10_20261024'
R8K = MZ / 'reports/step8_20261023/kernel/setup'
R20 = ROOT.parent / 'segment_ext/out'
DATA = Path(r'data/cubic')
NOTICE = 'Contains unpublished data, for internal use by the research group only'
DATASETS = ('CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'Rice210', 'UNPUB')
SEED = 20261112
for folder in ('tmp', 'setup', 'tables', 'audit', 'logs', 'gates', 'figures'):
    (OUT / folder).mkdir(exist_ok=True)
os.environ['TMP'] = os.environ['TEMP'] = str(OUT / 'tmp')
os.environ['MPLCONFIGDIR'] = str(OUT / 'tmp/matplotlib')
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'


def cap_self():
    """Windows Job Object hard per-process commitment ceiling, same R20 layout."""
    class Basic(ctypes.Structure):
        _fields_ = [('u', ctypes.c_longlong), ('j', ctypes.c_longlong), ('flags', wintypes.DWORD),
                    ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t), ('active', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(x, ctypes.c_ulonglong) for x in ('r', 'w', 'o', 'rb', 'wb', 'ob')]
    class Extended(ctypes.Structure):
        _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]
    k = ctypes.windll.kernel32
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    h = k.CreateJobObjectW(None, None)
    limit = Extended()
    limit.basic.flags = 0x100
    limit.process_memory = 3 * 1024**3
    if not h or not k.SetInformationJobObject(h, 9, ctypes.byref(limit), ctypes.sizeof(limit)) or not k.AssignProcessToJobObject(h, k.GetCurrentProcess()):
        raise RuntimeError('Cannot impose required process memory limit')
    k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    return h


_job_handle = cap_self()
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
_thread_limit = threadpool_limits(1)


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
    p = OUT / 'status.json'
    s = read(p) if p.exists() else {}
    s.setdefault('counts', {}).update(counts)
    s.update(status='RUNNING', stage=stage, updated_at=now(), errors=[],
             live_processes=[dict(pid=os.getpid(), stage=stage)], confidentiality=NOTICE)
    write(p, s)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def extract(path, names, namespace):
    """Execute selected AST definitions unchanged; omit source import-time writes/thread settings."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


sys.path.insert(0, str(R17 / 'scripts'))
import cv_core as rc
import cv_linear as rl
sys.path.insert(0, str(DATA / 'meta/step4'))
import leaf_tuning_common as r4
_thread_limit = threadpool_limits(1)


def parts_arrays(parts):
    return {s: [dict(outer=p.get('outer', i), train=np.asarray(p['train'], int),
                    test=np.asarray(p['test'], int), inner=[(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']])
                for i, p in enumerate(ps)] for s, ps in parts.items()}


def load(ds):
    folder = OUT / 'setup' / ds
    meta = read(folder / 'metadata.json')
    D = dict(name=ds, **meta)
    for name in ('Y', 'X', 'K', 'order', 'C', 'G'):
        p = folder / (name + '.npy')
        if p.exists(): D[name] = np.load(p, mmap_mode='r')
    D['parts'] = parts_arrays(read(folder / 'design.json')['partitions'])
    return D
