"""step8 kernel helpers. Fixed inputs are imported read-only."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '6'
os.environ['MPLBACKEND'] = 'Agg'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, re, time
import numpy as np
import pandas as pd
from scipy import stats

WORK = Path(__file__).resolve().parent
DATA = Path(r'data/cubic')
PROJECT = Path(r'maize_project')
OUT = PROJECT/'reports/step8_20261023/kernel'
SETUP = OUT/'setup'
PROTOCOL = DATA/'meta/step8/protocol_step8.json'
PROTOCOL_HASH = 'da5b032f76978fbb966e6ad0033be26910e11e8b216c9bce3b0e84ed11eae0f8'
SEED = 20261023
B = 10000
PRIMARY = ['Sucrose', 'Raffinose', 'Oleic acid', 'Linoleic acid', 'Palmitic acid',
           'log2(Oleic/Linoleic)', 'Lysine', 'Methionine', 'AA_index']
AA = ['Alanine','Arginine','Asparagine','Aspartic acid','Glutamic acid','Glycine',
      'Histidine','Isoleucine','Leucine','Lysine','Methionine','Phenylalanine',
      'Proline','Serine','Threonine','Tryptophan','Tyrosine','Valine']
TECHNICAL = ['Norvaline', 'Hydroxylamine']
SCHEMES = ['random','genetic']
sys.path.insert(0, str(DATA/'meta/step7'))
import step7_common as r7
r6 = r7.frozen()
r5, r4, cc = r6.r5, r6.r4, r6.cc

def clean_json(x):
    if isinstance(x, dict): return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray): return clean_json(x.tolist())
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, Path): return str(x)
    return x

def write_json(path, x):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean_json(x), ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def csv(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig')

def sha(path): return r7.sha256(path)

def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S ')+message, flush=True)

def progress(message):
    with (WORK/'PROGRESS.md').open('a', encoding='utf-8') as f:
        f.write('\n- '+time.strftime('%Y-%m-%d %H:%M:%S')+': '+message+'\n')
    log(message)

def slug(target):
    return {'log2(Oleic/Linoleic)':'ratio_Oleic_Linoleic'}.get(target, re.sub(r'[^\w.-]+','_',target))

def check_inputs():
    assert sha(PROTOCOL) == PROTOCOL_HASH, 'Protocol hash mismatch; stop'
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    records = [dict(section='protocol', name=PROTOCOL.name, path=str(PROTOCOL), expected=PROTOCOL_HASH, actual=sha(PROTOCOL), matches=True)]
    for section in ('shared_code','inputs'):
        for name, info in protocol[section].items():
            actual = sha(info['path'])
            records.append(dict(section=section, name=name, path=info['path'], expected=info['sha256'], actual=actual, matches=actual==info['sha256']))
    write_json(SETUP/'input_hash_checks.json', records)
    assert all(x['matches'] for x in records), 'Locked input hash mismatch; stop'
    return protocol

def parse_mwtab():
    lines = (DATA/'external/sucrose/ST003797_AN006242_mwtab.txt').read_text(encoding='utf-8').splitlines()
    factors = []
    for i,line in enumerate(lines):
        if not line.startswith('SUBJECT_SAMPLE_FACTORS'): continue
        a = line.split('\t')
        f = dict(x.strip().split(':',1) for x in a[3].split('|'))
        extra = dict(x.strip().split('=',1) for x in a[4].split(';') if '=' in x)
        raw = extra.get('RAW_FILE_NAME','')
        num = re.search(r'/(\d+)\.D(?:/|$)',raw)
        factors.append(dict(sample=a[2], genotype=f['Genotype'], tissue=f['Sample source'],
                            raw_file_name=raw, sample_no=int(num.group(1)) if num else np.nan, mwtab_row=i))
    start = lines.index('MS_METABOLITE_DATA_START')
    end = lines.index('MS_METABOLITE_DATA_END')
    names = lines[start+1].split('\t')[1:]
    values = [row.split('\t') for row in lines[start+3:end]]
    raw = pd.DataFrame([[float(v) if v else np.nan for v in row[1:]] for row in values],
                       index=[row[0] for row in values], columns=names).T
    return pd.DataFrame(factors).set_index('sample').loc[names].reset_index(), raw

def random_parts(n, seed=SEED):
    from sklearn.model_selection import KFold
    parts = []
    rows = np.arange(n)
    for k,(tr,te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(rows)):
        inner = [(tr[a],tr[b]) for a,b in KFold(3, shuffle=True, random_state=seed).split(tr)]
        parts.append(dict(outer=k,train=tr,test=te,inner=inner))
    return parts

def read_parts(cohort, scheme):
    data = json.loads((SETUP/f'partitions_{cohort}_{scheme}.json').read_text(encoding='utf-8'))
    return [dict(outer=p['outer'],train=np.asarray(p['train'],int),test=np.asarray(p['test'],int),
                 inner=[(np.asarray(a,int),np.asarray(b,int)) for a,b in p['inner']]) for p in data['partitions']]

def load_setup():
    protocol=check_inputs()
    assert PRIMARY==protocol['B_kernel']['targets']['primary']
    assert SEED==protocol['seed'] and B==10000
    hashes = json.loads((SETUP/'setup_hashes.json').read_text(encoding='utf-8'))
    for name,digest in hashes['files'].items():
        assert sha(SETUP/name)==digest, 'Setup freeze changed: '+name
    with np.load(SETUP/'kernel_data.npz',allow_pickle=False) as z:
        d = {k:z[k] for k in z.files}
    d['K'] = np.load(SETUP/'grm_kernel.npy', mmap_mode='r')
    return d

def load_kernel_geno(ids):
    """Same locked source and coding; permit seed-only genotyped MG lines.

    r7.load_geno deliberately rejects the 19 seed lines absent from leaf1379.
    No marker filtering/scaling is changed; r7.vanraden still defines the GRM.
    """
    ids = np.asarray(ids,dtype=str)
    assert len(set(ids))==len(ids)
    allowed=set(r7.cubic_ids())
    if set(ids).issubset(allowed): return r7.load_geno(ids)
    with np.load(r7.GENO,allow_pickle=False) as z:
        lookup={v:i for i,v in enumerate(z['ids'].astype(str))}
        rows=np.array([lookup[v] for v in ids])
        return np.asarray(z['G'][rows],dtype=np.float32)
