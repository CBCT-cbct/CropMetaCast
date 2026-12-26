# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 7 (2026-12-09): held-out rerun of the production procedures with the final grids of release v1.1
(cmcfix out/hol_v11, hol_v11_summary.py summary): S5a and S5b IPK production-procedure rows, S5c and S5d rice production-procedure
rows. The linear-model rows are unchanged (hol_v11_summary.py gate reproduces every v1.0 value of S5a-S5d with the documented
bootstrap keys); this script checks that the v1.1 summary files carry the same linear-model values as SD1."""
import openpyxl, re, sys, json, numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, EV = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
WHY = 'production procedure rerun on the development lines with the final grids of release v1.1 (held-out rerun hol_v11)'
GRID = {'HZAU_leaf': 'v1.2b', 'HZAU_grain': 'v1.2b', 'Rice210': 'v1.3b', 'IPK': 'v1.3a'}
INTS = {'n_heldout_lines', 'n_development_lines', 'n_metabolites', 'triage_top25_n', 'n_constant_predictions', 'n_splits'}


def put(ws, r, c, new, why=WHY):
    cur = ws.cell(r, c).value
    if isinstance(new, float) and np.isnan(new):
        new = None
    if cur != new:
        setv(ws, r, c, new, why=why)


def val(x, c, nd):
    if c in INTS:
        return int(x)
    return round(float(x), nd) if nd is not None else float(x)


def same_cell(old, new, nd):
    if old is None or new is None:
        return old is None and new is None
    if isinstance(old, str) or isinstance(new, str):
        return str(old) == str(new)
    return abs(float(old) - float(new)) <= (1e-12 if nd is not None else 1e-9 * max(1.0, abs(float(new))))


C = pd.read_csv(f'{EV}/S5c_rice_v11.csv')
A = pd.read_csv(f'{EV}/S5cd_rice_all_rows_v11.csv')
B = pd.read_csv(f'{EV}/S5ab_ipk_tool_v11.csv')
SP = pd.read_csv(f'{EV}/S5b_ipk_tool_spread_v11.csv').iloc[0]
FA = pd.read_csv(f'{EV}/family_agreement_v11.csv').set_index('dataset')
ws = wb['S5']
n_checked = 0

# ---- S5a: IPK production procedure, main split (4 decimals)
t, h, hdr, data = find_sub(ws, 'S5a')
m = B[B.main_split].iloc[0]
assert int(m.bootstrap_key) == 48
r = [r for r in data if ws.cell(r, col(hdr, 'dataset')).value == 'IPK' and ws.cell(r, col(hdr, 'layer')).value == 'TOOL']
assert len(r) == 1; r = r[0]
for c in hdr:
    if c in ('dataset', 'crop', 'layer', 'model', 'seed', 'note'):
        continue
    put(ws, r, col(hdr, c), val(m[c], c, 4))
put(ws, r, col(hdr, 'note'), 'canola production procedure (final grid %s of release v1.1) re-run on the 382 development lines (production models were trained on all 477 lines); re-selected family agrees with the production model card for %d of %d' % (GRID['IPK'], FA.loc['IPK', 'n_agree'], FA.loc['IPK', 'n_metabolites']))

# ---- S5b: IPK production procedure, 11 splits (full precision) and the spread row
t, h, hdr, data = find_sub(ws, 'S5b')
rows = [r for r in data if ws.cell(r, col(hdr, 'dataset')).value == 'IPK' and ws.cell(r, col(hdr, 'layer')).value == 'TOOL']
assert len(rows) == 12
PROVISIONAL = len(B) < 11
if PROVISIONAL:
    print('PROVISIONAL: IPK production procedure available for %d of 11 splits; S5b IPK rows of the other splits and the spread row are left as in v1.0' % len(B))
for r in rows:
    seed = ws.cell(r, col(hdr, 'seed')).value
    if PROVISIONAL and (isinstance(seed, str) or seed not in set(B.seed)):
        continue
    if isinstance(seed, str):
        assert seed == SP.seed
        for c in hdr:
            if c in SP.index and c not in ('dataset', 'crop', 'layer', 'seed', 'main_split'):
                put(ws, r, col(hdr, c), int(SP[c]) if c == 'n_heldout_lines' else str(SP[c]))
        continue
    b = B[B.seed == seed].iloc[0]
    for c in hdr:
        if c in ('dataset', 'crop', 'layer', 'seed', 'main_split'):
            continue
        put(ws, r, col(hdr, c), val(b[c], c, None))

# S5b main_split was written as the strings 'True'/'False' (S5d uses booleans): booleans, as in S5d
for r in data:
    v = ws.cell(r, col(hdr, 'main_split')).value
    if isinstance(v, str):
        assert v in ('True', 'False')
        setv(ws, r, col(hdr, 'main_split'), v == 'True', why='S5b main_split as booleans, as in S5d (final review minor)')

# ---- S5c: rice rows (4 decimals); linear-model rows must already equal the v1.1 summary
t, h, hdr, data = find_sub(ws, 'S5c')
assert len(data) == 8
for r in data:
    ds, layer = ws.cell(r, col(hdr, 'dataset')).value, ws.cell(r, col(hdr, 'layer')).value
    c_ = C[(C.dataset == ds) & (C.layer == layer)].iloc[0]
    for c in hdr:
        if c in ('dataset', 'crop', 'layer', 'model', 'seed', 'split_seeds', 'note'):
            continue
        new = c_[c] if c.endswith('_split_range') else val(c_[c], c, 4)
        if layer != 'production':
            assert same_cell(ws.cell(r, col(hdr, c)).value, new, 4), (ds, layer, c, ws.cell(r, col(hdr, c)).value, new)
            n_checked += 1
        else:
            put(ws, r, col(hdr, c), new)
    if layer == 'production':
        assert ws.cell(r, col(hdr, 'split_seeds')).value == c_.split_seeds
        put(ws, r, col(hdr, 'note'), 'final grid %s of release v1.1; lowest single-metabolite coverage %.3f (main split); re-selected family agrees with the production model card for %d of %d'
            % (GRID[ds], c_.coverage_min_per_metabolite, FA.loc[ds, 'n_agree'], FA.loc[ds, 'n_metabolites']))

# ---- S5d: rice rows (full precision)
t, h, hdr, data = find_sub(ws, 'S5d')
assert len(data) == 72
for r in data:
    ds, layer, seed = (ws.cell(r, col(hdr, k)).value for k in ('dataset', 'layer', 'seed'))
    a = A[(A.dataset == ds) & (A.layer == layer) & (A.seed == seed)]
    assert len(a) == 1, (ds, layer, seed); a = a.iloc[0]
    for c in hdr:
        if c in ('dataset', 'crop', 'layer', 'seed', 'main_split'):
            continue
        new = val(a[c], c, None)
        if layer != 'production':
            assert same_cell(ws.cell(r, col(hdr, c)).value, new, None), (ds, layer, seed, c, ws.cell(r, col(hdr, c)).value, new)
            n_checked += 1
        else:
            put(ws, r, col(hdr, c), new)

# ---- README version note
wr = wb['README']
s = wr.cell(6, 1).value
old = '; the other tables are as in version 1.0.'
assert s.count(old) == 1
setv(wr, 6, 1, s.replace(old, '; S4b, S4c and S4e flag-leaf rows come from the flag-leaf production procedure rerun with the v1.1 rice G-only grids, and the canola and rice production-procedure rows of S5a–S5d from the held-out rerun with the final grids of release v1.1 (the linear-model rows of S5 are unchanged); the other tables are as in version 1.0.'), why=WHY)
print('linear-model cells checked against the v1.1 summary:', n_checked)
wb.save(DST)
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print('changes', len(LOG))
