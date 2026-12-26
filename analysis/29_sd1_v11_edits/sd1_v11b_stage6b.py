# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 6b (2026-12-09): data review m6 and m28.
m6: S19c known genes are assigned to the segment of the nearest marker lifted to B73 v5 (code: 20_kernel_segment_scan/
known_genes_nearest_marker.py), instead of the segment whose v5 min-max range contains the gene; in 20 segments a few markers lift
to distant v5 positions, so that range was too wide. Three genes change (wri1, ask2: chr2_s04 -> chr2_s15; gols1: chr1_s01 ->
chr1_s05); the units row explains v5_start/v5_end of S19a.
m28: S5 units row defines A0_slope, A1_MAE (median absolute error), A1_bias, AUC_ED_r03, frac_metabolites_coverage_ge_0.80 and
n_constant_predictions."""
import openpyxl, re, sys, json, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, NEAR = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
N = pd.read_csv(NEAR).set_index('symbol')
ws = wb['S19']
t, h, hdr, data = find_sub(ws, 'S19c')
W6 = 'data review m6: gene assigned to the segment of the nearest marker lifted to B73 v5'
n = 0
for r in data:
    sym = ws.cell(r, col(hdr, 'symbol')).value
    old = ws.cell(r, col(hdr, 'seg_id')).value
    assert int(ws.cell(r, col(hdr, 'v5_pos')).value) == int(N.loc[sym, 'v5_pos']) and old == N.loc[sym, 'seg_stored']
    new = N.loc[sym, 'seg_nearest']
    if new != old:
        setv(ws, r, col(hdr, 'seg_id'), new, old=old, why=W6); n += 1
assert n == 3, n
s = ws.cell(t + 1, 1).value
setv(ws, t + 1, 1, s.rstrip() + ' Each gene is assigned to the segment of the nearest marker lifted to B73 v5.', why=W6)
u = ws.cell(2, 1).value
replace_in(ws, 2, 1, 'positions in bp (B73 v3 and v5)',
           'positions in bp (B73 v3 and v5); v5_start and v5_end: smallest and largest B73 v5 position of the markers of a segment lifted to the same chromosome (in 20 of the 198 segments some markers lift to distant v5 positions, so this range is wider than the segment)', why=W6)
ws = wb['S5']
replace_in(ws, 2, 1, 'A1 slope/intercept: calibration of held-out R2_G on A1; ',
           'A1 slope/intercept: calibration of held-out R2_G on A1; A0_slope: calibration slope of held-out R2 on E_D; A1_MAE: median absolute error of A1 against held-out R2 (median, not mean); A1_bias: median of A1 minus held-out R2; AUC_ED_r03: area under the ROC curve of E_D for r >= 0.3; frac_metabolites_coverage_ge_0.80: share of metabolites with held-out coverage >= 0.80; n_constant_predictions: metabolites with a constant held-out prediction (scored r = 0); ',
           why='data review m28: abbreviations of S5 defined (MAE is a median absolute error)')
wb.save(DST)
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print('changes', len(LOG))
