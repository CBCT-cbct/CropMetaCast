"""Shared paths, bounded outputs, authorization and loss-free serialization."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

DEFAULT_PATHS = Path(__file__).resolve().parents[1] / 'tuning_ext_paths.json'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def load_paths(path=None):
    return read_json(path or os.environ.get('R18_PATHS', DEFAULT_PATHS))

def load_protocol(path=None):
    return read_json(path or Path(load_paths()['PROTO18'])/'protocol_tuning_ext_submodels.json')

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def plain(value):
    if isinstance(value, dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    if isinstance(value, Path): return str(value)
    if hasattr(value, 'tolist'): return value.tolist()
    return value

def safe_path(path, paths=None):
    cfg = paths or load_paths()
    path = Path(path).resolve()
    roots = [Path(cfg[k]).resolve() for k in ('OUT18','EXT18')]
    if os.name != 'nt': roots.append(Path(cfg['SRV18']).resolve())
    if not any(path == r or path.is_relative_to(r) for r in roots):
        raise PermissionError('STOP: output outside authorized roots')
    return path

def atomic_json(path, value):
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temp,path)

def require_stage(stage, paths=None):
    if stage == 'A': return
    cfg = paths or load_paths()
    out = Path(cfg['OUT18'])
    gates = ['freeze_check.json','unit_tests.json','G1_c2_pilot.json']
    for name in gates:
        if read_json(out/'gates'/name).get('status') != 'PASS':
            raise PermissionError('Task A gate not passed: '+name)
    if read_json(out/'input_manifest_tuning_ext.json').get('status') != 'PASS':
        raise PermissionError('Input gate not passed')
    env = read_json(out/'gates/environment_check.json')
    if env.get('status') not in ('PASS','MISMATCH') or not env.get('execution_route','').startswith('E1'):
        raise PermissionError('Environment comparison not completed')
    if stage == 'B': return
    for name in ('G0_inputs.json','G1_c2_full.json','G5a_dryrun.json','G5_dryrun.json'):
        if read_json(out/'gates'/name).get('status') != 'PASS':
            raise PermissionError('Unblinding gate not passed: '+name)
    approval = read_json(out/'gates/unblinding_authorized.json')
    if approval.get('task') != 'C' or approval.get('step') != 8 or approval.get('authorized') is not True:
        raise PermissionError('Task C step 8 not authorized')

def runtime():
    cfg = load_paths()
    if os.name == 'nt': raise RuntimeError('E1: locked code executes only in compute-host container')
    sys.path.insert(0, cfg['R12SCRIPTS'])
    from g2_frozen import FrozenRuntime
    return FrozenRuntime(cfg['R12PROJECT'],cfg['R12DATA'])

def utc():
    return datetime.now(timezone.utc).isoformat()
