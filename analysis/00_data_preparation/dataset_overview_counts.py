"""Count columns of Supplementary Table 1a, computed from the prepared analysis matrices.

1a combines descriptive columns, taken from the original publications and repositories listed in
the table itself (columns 'references (G; T; M)' and 'public accessions and sources'; the source of
every column is given in S1c, data deposited in Zenodo), with count columns. This script recomputes the
count columns from the set-up bundles used by all analyses (see 01_atlas_accuracy and
11_production_models) and, when Supplementary Data 1 is given, compares them with 1a. It reads
Supplementary Data 1 in the layout of release v1.1 (sheet S1, sub-table S1a; see the numbering table in analysis/README.md).

Usage: python dataset_overview_counts.py [Supplementary_Data_1.xlsx]
Paths follow the folder conventions of analysis/README.md.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

SETUP = 'work/atlas/out/setup'            # CUBIC leaf/kernel, WiDiv, Rice210 bundles and genotype matrices
SETUP_EXT = 'work/atlas_ext/out/setup'    # AMP kernel and RIPR bundles
IPK = 'work/ipk_canola/out/data'          # IPK matrices
RICE = 'work/production_rice_canola_models/out/rice/data'   # HZAU leaf and grain matrices


def shape(p):
    return np.load(p, mmap_mode='r').shape


def maf_count(G, thr=0.05, min_call=0.9):
    """Markers kept by the VanRaden GRM rule of the analyses: call rate >= 0.9 and MAF >= 0.05 over all lines."""
    G = np.asarray(G, dtype=np.float32)
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    return int(((call >= min_call) & (np.minimum(p, 1 - p) >= thr)).sum())


def counts():
    rows = []
    for ds, gname in (('CUBIC_leaf', 'CUBIC'), ('CUBIC_kernel', 'CUBIC'), ('WiDiv', 'WiDiv'), ('Rice210', 'Rice210')):
        d = os.path.join(SETUP, ds)
        md = json.load(open(os.path.join(d, 'metadata.json'), encoding='utf-8'))
        G = np.load(os.path.join(SETUP, 'genotypes', gname + '.npy'), mmap_mode='r')
        x = os.path.join(d, 'X.npy')
        rows.append(dict(dataset=ds, lines=md['n'], G_markers_source=G.shape[1],
                         G_markers_call09_MAF005_all_lines=maf_count(G) if ds == 'WiDiv' else G.shape[1],
                         T_features=shape(x)[1] if os.path.exists(x) else None,
                         metabolite_features=shape(os.path.join(d, 'Y.npy'))[1]))
    for ds in ('AMP_kernel', 'Canola_RIPR'):
        d = os.path.join(SETUP_EXT, ds)
        rows.append(dict(dataset=ds, lines=shape(os.path.join(d, 'Y.npy'))[0], G_markers_source=None,
                         G_markers_call09_MAF005_all_lines=shape(os.path.join(d, 'G.npy'))[1],
                         T_features=shape(os.path.join(d, 'X.npy'))[1], metabolite_features=shape(os.path.join(d, 'Y.npy'))[1]))
    for ds in ('HZAU_leaf', 'HZAU_grain'):
        z = np.load(os.path.join(RICE, ds + '.npz'), allow_pickle=True)
        rows.append(dict(dataset=ds, lines=z['Y'].shape[0], G_markers_source=z['G_raw'].shape[1],
                         G_markers_call09_MAF005_all_lines=z['G_raw'].shape[1], T_features=None, metabolite_features=z['Y'].shape[1]))
    rows.append(dict(dataset='IPK', lines=shape(os.path.join(IPK, 'M.npy'))[0], G_markers_source=shape(os.path.join(IPK, 'G_raw.npy'))[1],
                     G_markers_call09_MAF005_all_lines=shape(os.path.join(IPK, 'G_maf.npy'))[1],
                     T_features=shape(os.path.join(IPK, 'T_log2.npy'))[1], metabolite_features=shape(os.path.join(IPK, 'M.npy'))[1]))
    return pd.DataFrame(rows)


NAMES = {'CUBIC_leaf': 'CUBIC leaf', 'CUBIC_kernel': 'CUBIC kernel', 'WiDiv': 'WiDiv', 'AMP_kernel': 'AMP kernel',
         'Rice210': 'Rice210', 'HZAU_leaf': 'HZAU leaf', 'HZAU_grain': 'HZAU grain', 'IPK': 'IPK', 'Canola_RIPR': 'RIPR'}


def to_int(v):
    v = str(v).replace(',', '').split(' ')[0]
    return int(v) if v.isdigit() else None


def load_dataset_table(path):
    """Return training dataset descriptors from either edition of Supplementary Data 1."""
    with pd.ExcelFile(path) as book:
        sheet = next((n for n in ('Table 1', 'S1') if n in book.sheet_names), None)
        if sheet is None:
            raise ValueError('Expected worksheet Table 1 or S1')
        raw = pd.read_excel(book, sheet_name=sheet, header=None, dtype=object)
    start = next((i for i, v in raw[0].items() if str(v).strip().startswith(('1a |', 'S1a |'))), None)
    if start is None:
        raise ValueError('Missing training sub-table 1a or S1a')
    hr = next((i for i in range(start+1, min(start+6, len(raw))) if str(raw.iat[i, 0]).strip() == 'dataset'), None)
    if hr is None:
        raise ValueError('Training dataset header is missing')
    s1 = raw.iloc[hr+1:hr+1+len(NAMES)].copy()
    s1.columns = [str(x) for x in raw.iloc[hr]]
    s1 = s1.set_index('dataset', verify_integrity=True)
    if set(s1.index) != set(NAMES.values()):
        raise ValueError('Unexpected datasets in Supplementary Table 1a')
    return s1


if __name__ == '__main__':
    c = counts()
    c.to_csv('dataset_overview_counts.csv', index=False)
    print(c.to_string())
    if len(sys.argv) > 1:
        s1 = load_dataset_table(sys.argv[1])
        for _, r in c.iterrows():
            ref = s1.loc[NAMES[r.dataset]]
            for col, mine in (('lines analysed', r.lines), ('G markers used', r.G_markers_call09_MAF005_all_lines),
                              ('T features (before filtering)', r.T_features), ('metabolite features', r.metabolite_features)):
                sd1 = to_int(ref[col])
                if sd1 is not None and mine is not None and int(mine) != sd1:
                    print(f'{NAMES[r.dataset]}: {col} = {sd1} in S1a, {int(mine)} computed')
