# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 2: S3a HZAU rows (named top ten from release v1.1 production models, names from Chen et al. 2014/2016 via the
R4 HZAU feature annotation), S11b and S14d labels, README notes. Same logging as stage 1."""
import openpyxl, re, sys, json, numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
sys.path.insert(0, HERE)
SRC, DST, LOGP, ANNOT = sys.argv[1:5]
import importlib.util
spec = importlib.util.spec_from_file_location('s1', os.path.join(HERE, 'sd1_v11b.py'))
wb = openpyxl.load_workbook(SRC)
LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())

# S3a HZAU: replace the two placeholder rows by the ten best-predicted named metabolites per tissue
ws = wb['S3']; t, h, hdr, data = find_sub(ws, 'S3a')
ph = [r for r in data if str(ws.cell(r, col(hdr, 'dataset')).value).startswith('HZAU')]
assert len(ph) == 2 and all(str(ws.cell(r, col(hdr, 'metabolite')).value).startswith('not_available') for r in ph)
S21a = read_sub('S21', 'S21a')
an = pd.read_csv(ANNOT)
new_rows = []
for tis, ref in (('leaf', 'Chen et al. 2014 Nat Genet Supplementary Table 3'), ('grain', 'Chen et al. 2016 Nat Commun Supplementary Data 2')):
    ds = 'HZAU_' + tis
    s = S21a[S21a.dataset == ds].copy(); s['fid'] = s.model_id.str.replace(ds + '_', '', regex=False)
    m = s.merge(an[(an.tissue == tis) & (an.named)][['feature_id', 'name']], left_on='fid', right_on='feature_id')
    m = m.sort_values('r_random', ascending=False, kind='stable').head(10).reset_index(drop=True)
    for k, rr in m.iterrows():
        new_rows.append([ds, 'production, random (2 repeats)', k + 1, rr.fid, str(rr['name']).strip(), round(float(rr.r_random), 4),
                         round(float(rr.R2_random), 4), f'named features only; names from {ref}'])
first = ph[0]
ws.delete_rows(first, 2)
ws.insert_rows(first, len(new_rows))
for i, vals in enumerate(new_rows):
    for j, v in enumerate(vals, start=1):
        ws.cell(first + i, j).value = v
LOG.append(dict(sheet='S3', cell=f'S3a rows {first}-{first + len(new_rows) - 1}', old='2 placeholder rows (not_available)', new=f'{len(new_rows)} rows: HZAU leaf and grain named top ten (release v1.1)', why='data review M9'))
t, h, hdr, data = find_sub(ws, 'S3a'); title_n(ws, t, len(data))

# S11b labels (from S11a medians: leaf G+T -0.0527, leaf G -0.0461)
ws = wb['S11']; t, h, hdr, data = find_sub(ws, 'S11b')
setv(ws, data[0], col(hdr, 'dataset'), 'CUBIC leaf (G+T)', old='CUBIC leaf', why='m9; S11a leaf G+T median dr -0.053')
setv(ws, data[1], col(hdr, 'dataset'), 'CUBIC leaf (G)', old='CUBIC leaf', why='m9; S11a leaf G median dr -0.046')
# S14d labels of the last three rows (S14g: n = 50, 100, all)
ws = wb['S14']; t, h, hdr, data = find_sub(ws, 'S14d')
for r, lab in zip(data[-3:], ('LIN-T minus LIN-G, 50 training lines', 'LIN-T minus LIN-G, 100 training lines', 'LIN-T minus LIN-G, all training lines')):
    setv(ws, r, col(hdr, 'layer_or_model'), lab, old='LIN-T minus LIN-G', why='m9; S14g')

# README: S22 data rows, rounding note
ws = wb['README']
for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
    if row[0].value == 'Supplementary Table S22':
        for c in row:
            if c.value == 103:
                setv(ws, c.row, c.column, 105, old=103, why='m15: S22 has 5 + 80 + 20 data rows')
replace_in(ws, 3, 1, 'Each table is on its own sheet (S1-S24): caption row, units row, then stacked sub-tables (a, b, ...), each with a title row, a source row and a header row.',
           'Each table is on its own sheet (S1-S24): caption row, units row, then stacked sub-tables (a, b, ...), each with a title row, a source row and a header row. Values are copied from the source data without rounding, except S2a, S5a and S5c (four decimals) and S21b (three decimals).', why='m15')
for sh, note in (('S2', ' S2a is rounded to four decimals.'), ('S5', ' S5a and S5c are rounded to four decimals.'), ('S21', ' S21b is rounded to three decimals.')):
    w = wb[sh]
    cur = w.cell(3, 1).value
    assert isinstance(cur, str) and 'without rounding' in cur, (sh, cur)
    setv(w, 3, 1, cur.rstrip() + note, why='m15')

json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST)
print('stage-2 changes', len(LOG))
