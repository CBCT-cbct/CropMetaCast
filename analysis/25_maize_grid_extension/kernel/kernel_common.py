"""Frozen kernel fitting functions with portable I/O. Inputs: $MAIZE_KERNEL_INPUTS (default ../inputs);
outputs: $MAIZE_KERNEL_OUT."""
import json, re, time, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from original_ridge import center_trace,masked_ridge
from original_label_spline import order_residual_labels

WORK=Path(__file__).resolve().parent
SETUP=Path(os.environ.get('MAIZE_KERNEL_INPUTS', str(WORK.parent/'inputs')))
OUT=Path(os.environ['MAIZE_KERNEL_OUT'])
cc=SimpleNamespace(center_trace=center_trace,masked_ridge=masked_ridge,order_residual_labels=order_residual_labels,
                   ALPHAS=json.loads((SETUP/'alpha_t.json').read_text()))
r4=SimpleNamespace(FINE_ALPHAS=[float(a) for a in 10.0**np.linspace(-7,3,41)],
                   TAU=json.loads((SETUP/'tau.json').read_text())['tau_genetic_exclusion'])
SEED = 20261023
AA = ['Alanine', 'Arginine', 'Asparagine', 'Aspartic acid', 'Glutamic acid', 'Glycine', 'Histidine', 'Isoleucine', 'Leucine', 'Lysine', 'Methionine', 'Phenylalanine', 'Proline', 'Serine', 'Threonine', 'Tryptophan', 'Tyrosine', 'Valine']
SCHEMES = ['random', 'genetic']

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

def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S ')+message, flush=True)

def slug(target):
    return {'log2(Oleic/Linoleic)':'ratio_Oleic_Linoleic'}.get(target, re.sub(r'[^\w.-]+','_',target))

def read_parts(cohort, scheme):
    data = json.loads((SETUP/f'partitions_{cohort}_{scheme}.json').read_text(encoding='utf-8'))
    return [dict(outer=p['outer'],train=np.asarray(p['train'],int),test=np.asarray(p['test'],int),
                 inner=[(np.asarray(a,int),np.asarray(b,int)) for a,b in p['inner']]) for p in data['partitions']]

def progress(message):
    log(message)

def load_setup():
    with np.load(SETUP/'kernel_data.npz',allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    d['K']=np.load(SETUP/'grm_kernel.npy',mmap_mode='r')
    return d
