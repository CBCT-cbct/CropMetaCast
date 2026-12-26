# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 6a (2026-12-09): rice flag-leaf panel (S4b flag-leaf rows, S4c, S4e) from the production procedure rerun with the
release v1.1 rice G-only grids (cmcfix out/a4_v11/v1.2b). Each block is first matched row by row to the v1.0 A4 outputs."""
import openpyxl, re, sys, json, numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, A4 = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
E0, E1 = pd.read_csv(f'{A4}/v1.0/r37_A4_estimands_rows.csv'), pd.read_csv(f'{A4}/v1.2b/r37_A4_estimands_rows.csv')
V0, V1 = pd.read_csv(f'{A4}/v1.0/r37_A4_flagleaf_blind.csv'), pd.read_csv(f'{A4}/v1.2b/r37_A4_flagleaf_blind.csv')
assert (E0[['population', 'estimand', 'statistic']].values == E1[['population', 'estimand', 'statistic']].values).all()
def num(v): return np.nan if v is None else float(v)
def put(ws, r, c, new, why):
    cur = ws.cell(r, c).value
    if isinstance(new, float) and np.isnan(new): new = None
    if cur != new: setv(ws, r, c, new, why=why)
WHY = 'flag-leaf production procedure rerun with the release v1.1 rice G-only grids (A4 v1.2b)'
ws = wb['S4']
# S4b flag-leaf rows (positional, same order as the A4 estimands file)
t, h, hdr, data = find_sub(ws, 'S4b')
rows = [r for r in data if str(ws.cell(r, col(hdr, 'population')).value).startswith('Flagleaf')]
assert len(rows) == len(E0) == 117
for r, (_, a), (_, b) in zip(rows, E0.iterrows(), E1.iterrows()):
    assert ws.cell(r, col(hdr, 'population')).value == a.population
    for c_ in ('estimate', 'ci_lo', 'ci_hi'):
        assert np.isclose(num(ws.cell(r, col(hdr, c_)).value), a[c_], atol=1e-9, equal_nan=True), (r, c_)
    assert int(ws.cell(r, col(hdr, 'n')).value) == int(a.n)
    put(ws, r, col(hdr, 'n'), int(b.n), WHY)
    for c_ in ('estimate', 'ci_lo', 'ci_hi'): put(ws, r, col(hdr, c_), float(b[c_]), WHY)
# S4c per metabolite
t, h, hdr, data = find_sub(ws, 'S4c')
M = {'development_R2_selected': 'internal_R2_selected', 'development_R2_LING': 'internal_R2_LING', 'n_heldout_obs': 'n_blind_obs', 'heldout_R2': 'blind_R2',
     'heldout_R2_LING': 'blind_R2_LING', 'heldout_cover90': 'blind_cover90', 'heldout_halfwidth_over_sd': 'blind_halfwidth_over_sd'}
assert len(data) == len(V0) == 267
for r, (_, a), (_, b) in zip(data, V0.iterrows(), V1.iterrows()):
    assert ws.cell(r, col(hdr, 'trait')).value == a.trait and str(ws.cell(r, col(hdr, 'compound')).value) == str(a.compound)
    for c_ in hdr:
        src = M.get(c_, c_)
        if src not in V0.columns: continue
        old = ws.cell(r, col(hdr, c_)).value
        if isinstance(a[src], (float, np.floating)) or c_ in M:
            if not (old is None and pd.isna(a[src])):
                assert np.isclose(num(old), float(a[src]), atol=1e-9, equal_nan=True), (r, c_, old, a[src])
            v = b[src]; v = None if pd.isna(v) else (int(v) if c_ == 'n_heldout_obs' else float(v))
            put(ws, r, col(hdr, c_), v, WHY)
        else:
            assert str(old) == str(a[src]), (r, c_)
            put(ws, r, col(hdr, c_), b[src] if not isinstance(b[src], np.integer) else int(b[src]), WHY)
# S4e pooled coverage
t, h, hdr, data = find_sub(ws, 'S4e')
for r in data:
    pop, st = ws.cell(r, 1).value, ws.cell(r, 2).value
    a = E0[(E0.population == pop) & (E0.statistic == st)].iloc[0]; b = E1[(E1.population == pop) & (E1.statistic == st)].iloc[0]
    assert np.isclose(num(ws.cell(r, col(hdr, 'estimate')).value), a.estimate, atol=1e-9)
    for c_ in ('estimate', 'ci_lo', 'ci_hi'): put(ws, r, col(hdr, c_), float(b[c_]), WHY)
for code in ('S4c', 'S4e'):
    t, h, hdr, data = find_sub(ws, code)
    s = ws.cell(t + 1, 1).value
    if 'release v1.1 rice G-only grids' not in s:
        setv(ws, t + 1, 1, s.rstrip() + ' Production procedure rerun with the release v1.1 rice G-only grids (development-line cross-validation, half-widths and the final refit); the held-out predictions of the selected models are unchanged.', why=WHY)
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-6a changes', len(LOG))
