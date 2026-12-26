"""Prepare fixed real inputs, preserving inherited transformations.

PC light file conversion only: one process, one BLAS thread, no model fits,
no metric/outcome summaries. Fixed inputs are verified before data access.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import csv
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import zipfile
from datetime import datetime, timezone
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DEST = Path('data/cubic/external/step18/group_transfer/real_inputs')
PRIOR = DEST.parent / 'g2_inputs'
WORK = ROOT.parent
PROJECT = WORK.parent.parent
MZ = PROJECT / 'maize_metabolome_prediction'
AMP = WORK / 'step10_amp' / 'amp_kernel'
FIX = WORK / 'step10_amp_fix' / 'amp_fix'
R17 = MZ / 'reports' / 'step17_20261104' / 'replication'
TMP = DEST / 'tmp'
for _name in ('TMP', 'TEMP', 'TMPDIR', 'JOBLIB_TEMP_FOLDER'):
    os.environ[_name] = str(TMP)
import numpy as np

SOURCES = {}
EXPECTED = {}
EXPECTED_ORIGIN = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def key(path):
    return str(Path(path).resolve()).casefold()


def pin(path, sha, origin):
    k = key(path)
    if k in EXPECTED and EXPECTED[k] != sha:
        raise RuntimeError('Conflicting source hashes: ' + str(path))
    EXPECTED[k], EXPECTED_ORIGIN[k] = sha, origin


def source(path, *, require_pinned=True):
    path = Path(path)
    if str(path) in SOURCES:
        return path
    k = key(path)
    actual = digest(path)
    expected = EXPECTED.get(k)
    if require_pinned and not expected:
        raise RuntimeError('Source missing from fixed provenance chain: ' + str(path))
    if expected and actual != expected:
        raise RuntimeError('Source SHA256 mismatch: ' + str(path))
    SOURCES[str(path)] = dict(path=str(path), bytes=path.stat().st_size,
                              sha256=actual, expected_sha256=expected,
                              verification='MATCH' if expected else 'RECORDED_NEW_SOURCE',
                              expected_origin=EXPECTED_ORIGIN.get(k))
    return path


def read(path):
    return json.loads(source(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def save(name, array):
    path = DEST / (name + '.npy')
    temp = DEST / (name + '.tmp.npy')
    np.save(temp, array, allow_pickle=False)
    temp.replace(path)
    return path.name


def resource():
    if os.name != 'nt':
        return dict(single_process=True, BLAS_threads=1)
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    handle = kernel.GetCurrentProcess()
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    if not kernel.SetPriorityClass(handle, 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    class PMC(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    p = PMC(); p.cb = ctypes.sizeof(p)
    fn = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    fn.argtypes = (wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD)
    if not fn(handle, ctypes.byref(p), p.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if p.PeakWorkingSetSize > 3 * 1024**3:
        raise RuntimeError('PC 3 GB memory cap exceeded')
    return dict(single_process=True, BLAS_threads=1, below_normal_priority=True,
                peak_working_set_bytes=int(p.PeakWorkingSetSize))


def eligibility_check(data, Y, AA=None):
    for j, target in enumerate(data['targets']):
        observed = np.isfinite(AA).all(1) if target['name'] == 'AA_index' else np.isfinite(Y[:, j])
        expected = np.zeros(len(data['ids']), bool)
        expected[target['eligible_rows']] = True
        if not np.array_equal(observed, expected):
            raise RuntimeError('Fixed response eligibility mismatch: ' + target['name'])


def prepare_amp(data, stage10):
    fixed = read(FIX / 'target_mapping_corrected.json')
    original = read(AMP / 'target_mapping.json')
    manifest = read(FIX / 'prefit_manifest.json')
    for rel, sha in manifest['artifacts'].items():
        pin(FIX / rel, sha, str(FIX / 'prefit_manifest.json'))
    Y = np.full((len(data['ids']), len(data['target_names'])), np.nan, float)
    AA = np.full((len(data['ids']), 16), np.nan, float)
    pos = {sid: i for i, sid in enumerate(data['ids'])}
    for name in ('Lysine', 'Methionine', 'AA_index'):
        info = fixed['targets'][name]
        path = source(FIX / 'checkpoints' / ('data_' + info['slug'] + '.npz'))
        with np.load(path, allow_pickle=False) as z:
            ids = z['ids'].astype(str).tolist()
            assert ids == info['analysis_ids']
            values = z['components'].astype(float)
            rows = [pos[sid] for sid in ids]
            if name == 'AA_index':
                assert values.shape == (len(ids), 16)
                AA[rows] = values
            else:
                assert values.shape == (len(ids), 1)
                Y[rows, data['target_names'].index(name)] = values[:, 0]
    # Oil is transformed exactly as the fixed mapping specifies, from the
    # original hash-pinned source. No response/environment rule is reselected.
    import pandas as pd
    oil_info = stage10['inputs']['P-012_AMP_agri_AA_Oil.xls']
    pin(oil_info['path'], oil_info['sha256'], 'fixed protocol.inputs')
    oil = pd.read_excel(source(oil_info['path']), sheet_name='phenotype')
    oil.index = [re.sub(r'[\s_-]', '', str(v).upper()) for v in oil['*stock_name']]
    if not oil.index.is_unique:
        raise RuntimeError('Ambiguous normalized oil source IDs')
    for name in data['target_names']:
        if name in fixed['targets']:
            continue
        info = original['targets'][name]
        columns = info['mapping']['columns']
        if name == 'log2(Oleic/Linoleic)':
            a, b = [pd.to_numeric(oil[c], errors='coerce') for c in columns]
            values = np.log2(a.where(a > 0)) - np.log2(b.where(b > 0))
        else:
            values = pd.to_numeric(oil[columns[0]], errors='coerce').astype(float)
            values = values.where(np.isfinite(values))
            if info['mapping']['transform'] == 'log2':
                values = np.log2(values)
            elif info['mapping']['transform'] != 'raw':
                raise RuntimeError('Unexpected fixed oil transformation')
        ids = info['analysis_ids']
        Y[[pos[sid] for sid in ids], data['target_names'].index(name)] = values.loc[ids].to_numpy(float)
    eligibility_check(data, Y, AA)
    data['arrays']['Y'] = save('AMP_Y', Y)
    data['arrays']['AA16'] = save('AMP_AA16_components', AA)
    data['AA16_component_names'] = fixed['targets']['AA_index']['components']
    data['Y_AA_index_column'] = 'NaN placeholder only; construct from AA16 using actual training/reference rows'
    data['response_preparation'] = 'Hash-pinned T4b corrected transformed LCMS components; hash-pinned original oil source with fixed T4 mapping transforms; no new environment correction'
    del oil, Y, AA
    gc.collect()


def prepare_widiv(data, segment):
    inp = MZ / 'data' / 'paired653_v1' / 'inputs.npz'
    target = MZ / 'data' / 'paired653_v1' / 'targets.npz'
    cov = MZ / 'data' / 'processed' / 'maize654_GTM.npz'
    for path in (inp, target, cov):
        pin(path, segment['inputs']['source::' + str(path)], 'fixed protocol.inputs')
    with np.load(source(inp), allow_pickle=False) as z:
        assert z['ids'].astype(str).tolist() == data['ids']
        data['arrays']['T'] = save('WiDiv_T', z['T'])
        data['arrays']['genes'] = save('WiDiv_genes', z['gene_names'].astype(str))
        data['T_shape'] = list(z['T'].shape)
    with np.load(source(target), allow_pickle=False) as z:
        assert z['ids'].astype(str).tolist() == data['ids']
        names = z['metabolite_names'].astype(str).tolist()
        cols = [names.index(n) for n in data['target_names']]
        Y = z['Y'][:, cols].astype(float)
        assert np.array_equal(np.isfinite(Y), z['observed_mask'][:, cols])
    with np.load(source(cov), allow_pickle=False) as z:
        ids = z['ids'].astype(str).tolist()
        positions = {sid: i for i, sid in enumerate(ids)}
        C = z['C'][[positions[sid] for sid in data['ids']]].astype(float)
        data['C_names'] = z['covariate_names'].astype(str).tolist()
    assert np.isfinite(C).all()
    eligibility_check(data, Y)
    data['arrays']['Y'] = save('WiDiv_Y_log2_line_means', Y)
    data['arrays']['C'] = save('WiDiv_C', C)
    data['T_kind'] = 'widiv_log1p_tpm'
    data['response_preparation'] = 'Unmodified inherited targets.npz Y (log2 line means); inherited maize654_GTM C aligned by exact ids. OLS must be refitted on actual training rows.'
    del Y, C
    gc.collect()


def prepare_canola(data):
    import openpyxl
    path = source(Path(data['source_paths']['M_eligibility_only']))
    with zipfile.ZipFile(path) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read('mmc1.zip'))) as inner:
            wb = openpyxl.load_workbook(io.BytesIO(inner.read('Appendix1_Cultivars_GSL.xlsx')),
                                       read_only=True, data_only=True)
    rows = wb['Leaf_mean'].iter_rows(values_only=True)
    for _ in range(4): next(rows)
    names = [str(v).strip() for v in next(rows)[4:18]]
    assert names == data['target_names']
    Y = np.full((len(data['ids']), 14), np.nan, float)
    pos = {sid: i for i, sid in enumerate(data['ids'])}
    found = set()
    for row in rows:
        sid = str(row[0])
        if sid not in pos: continue
        assert sid not in found
        found.add(sid)
        for j, value in enumerate(row[4:18]):
            if isinstance(value, (int, float)) and math.isfinite(value):
                Y[pos[sid], j] = float(value)
    wb.close()
    eligibility_check(data, Y)
    data['arrays']['Y'] = save('canola_Y_leaf_means', Y)
    data['response_preparation'] = 'Supplied Leaf_mean worksheet per-line means, fourteen fixed glucosinolates; no additional transformation'
    del Y
    gc.collect()


def main():
    DEST.mkdir(parents=True, exist_ok=True); TMP.mkdir(exist_ok=True)
    resource()
    freeze_path = ROOT / 'out' / 'freeze_record.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8-sig'))
    for item in freeze['protocol_files']:
        pin(ROOT / 'out' / item['name'], item['pc_sha256'], 'freeze_record')
    protocol = read(ROOT / 'out' / 'protocol_group.json')
    mi = protocol['input_manifest']
    pin(mi['path'], mi['sha256'], 'fixed protocol.input_manifest')
    with source(mi['path']).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f): pin(row['path'], row['sha256'], 'fixed input_sha256_manifest.csv')
    for spec in (protocol['prepared_metadata'], protocol['prepared_manifest'], protocol['prepared_all_files_manifest']):
        pin(spec['path'], spec['sha256'], 'fixed protocol prepared input')
    metadata = read(PRIOR / 'metadata.json')
    for manifest_name in ('manifest.json', 'all_files_sha256.json'):
        path = PRIOR / manifest_name
        if path.exists():
            manifest = read(path)
            for entry in manifest['files']:
                pin(PRIOR / entry['name'], entry['sha256'], manifest_name)
    # All existing features remain unmodified. Their bare filenames resolve in
    # the runner's existing /work/inputs fallback on the server; new arrays
    # resolve in /work/real_inputs. PC source provenance is explicit below.
    for dataset, data in metadata['datasets'].items():
        if dataset == 'WiDiv':
            data['arrays'] = dict(G='WiDiv_G.npy', markers='WiDiv_markers.npy')
        for name, rel in list(data['arrays'].items()):
            source(PRIOR / rel)
        data['frozen_feature_directory_PC'] = str(PRIOR)
    stage10 = read(Path('data/cubic/meta/step10/protocol_step10.json'))
    segment = read(R17 / 'protocol' / 'protocol_segment_replication.json')
    # Read and hash the exact inherited response implementations as provenance;
    # they are not imported, because old runtimes may perform writes on import.
    source(R17 / 'scripts' / 'cv_core.py')
    source(FIX / 'scripts' / 'prepare_amp.py')
    prepare_amp(metadata['datasets']['AMP'], stage10)
    prepare_widiv(metadata['datasets']['WiDiv'], segment)
    prepare_canola(metadata['datasets']['canola'])
    metadata.update(created_utc=utc(), status='PREPARED_REAL_INPUTS_NO_FITS',
                    outcome_access='Real transformed responses prepared without metric/outcome summaries',
                    response_decision=protocol['responses'], resources=resource(),
                    source_files=list(SOURCES.values()), fits_started=0,
                    protocol_sha256=digest(ROOT / 'out' / 'protocol_group.json'))
    write(DEST / 'metadata.json', metadata)
    files = [dict(name=p.name, bytes=p.stat().st_size, sha256=digest(p))
             for p in sorted(DEST.iterdir()) if p.is_file() and p.suffix in ('.npy', '.json') and p.name != 'manifest.json']
    scripts = [dict(name=n, sha256=digest(ROOT / 'scripts' / n)) for n in
               ('group_prepare.py', 'group_responses.py')]
    write(DEST / 'manifest.json', dict(created_utc=utc(), files=files,
                                     sources=list(SOURCES.values()), scripts=scripts,
                                     resources=resource(), no_model_fits=True,
                                     no_outcome_metric_summaries=True))
    print(json.dumps(dict(status='PREPARED_REAL_INPUTS_NO_FITS', destination=str(DEST),
                          n_artifacts=len(files), n_verified_sources=len(SOURCES), resources=resource())))


if __name__ == '__main__':
    main()
