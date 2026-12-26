"""family_panel_stage.py -- build compact, self-contained per-dataset bundles for Track P,
so the server job does not need the source trees in local folders. Run LOCALLY only.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_lib as L
import family_panel_data as D

OUT_DATA = os.path.join(os.path.dirname(HERE), 'data')
os.makedirs(OUT_DATA, exist_ok=True)


def stage_cubic_leaf():
    ds = D.load_cubic_leaf()
    outer = [dict(train=tr.tolist(), test=te.tolist()) for tr, te in ds['outer_folds']]
    np.savez_compressed(os.path.join(OUT_DATA, 'CUBIC_leaf.npz'),
                         X=ds['X'].astype(np.float32), G=ds['G'].astype(np.float32), K=ds['K'].astype(np.float64),
                         Y=ds['Y'].astype(np.float64))
    with open(os.path.join(OUT_DATA, 'CUBIC_leaf.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(name='CUBIC_leaf', n=ds['n'], targets=ds['targets'], outer_folds=outer,
                        has_T=True, has_G=True), f)
    print('CUBIC_leaf staged', ds['X'].shape, ds['G'].shape, ds['Y'].shape)


def stage_rice210():
    ds = D.load_rice210()
    outer = [dict(train=tr.tolist(), test=te.tolist()) for tr, te in ds['outer_folds']]
    np.savez_compressed(os.path.join(OUT_DATA, 'Rice210.npz'),
                         X=ds['X'].astype(np.float32), G=ds['G'].astype(np.float32), K=ds['K'].astype(np.float64),
                         Y=ds['Y'].astype(np.float64))
    with open(os.path.join(OUT_DATA, 'Rice210.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(name='Rice210', n=ds['n'], targets=ds['targets'], outer_folds=outer,
                        has_T=True, has_G=True), f)
    print('Rice210 staged', ds['X'].shape, ds['G'].shape, ds['Y'].shape)


def stage_hzau(tissue):
    ds = D.load_hzau(tissue)
    outer = [dict(train=tr.tolist(), test=te.tolist()) for tr, te in ds['outer_folds']]
    np.savez_compressed(os.path.join(OUT_DATA, f'HZAU_{tissue}.npz'),
                         K=ds['K'].astype(np.float64), Y=ds['Y'].astype(np.float64),
                         geno_rows=ds['geno_rows'].astype(np.int64))
    with open(os.path.join(OUT_DATA, f'HZAU_{tissue}.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(name=ds['name'], n=ds['n'], targets=ds['targets'], outer_folds=outer,
                        has_T=False, has_G=True, n_eligible=ds['n_eligible'], n_total_feat=ds['n_total_feat']), f)
    print(f'HZAU_{tissue} staged', ds['K'].shape, ds['Y'].shape, 'eligible', ds['n_eligible'], '/', ds['n_total_feat'])


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'cubic'):
        stage_cubic_leaf()
    if which in ('all', 'rice'):
        stage_rice210()
    if which in ('all', 'hzau'):
        stage_hzau('leaf')
        stage_hzau('grain')
