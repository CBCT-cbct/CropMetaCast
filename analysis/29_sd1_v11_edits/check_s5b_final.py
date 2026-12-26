"""Check of the final SD1 S5b IPK production-procedure rows against the held-out summary files (hol_v11_summary.py summary):
11 split rows at full precision and the spread row as written; also S5a IPK TOOL row (4 decimals). Prints a short report."""
import sys, re, json, openpyxl, pandas as pd, numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
SD1, EV = sys.argv[1], sys.argv[2]
wb = openpyxl.load_workbook(SD1); ws = wb['S5']
B = pd.read_csv(f'{EV}/S5ab_ipk_tool_v11.csv'); SP = pd.read_csv(f'{EV}/S5b_ipk_tool_spread_v11.csv').iloc[0]
assert len(B) == 11 and sorted(B.seed) == list(range(20261120, 20261131))
t, h, hdr, data = find_sub(ws, 'S5b')
rows = [r for r in data if ws.cell(r, col(hdr, 'dataset')).value == 'IPK' and ws.cell(r, col(hdr, 'layer')).value == 'TOOL']
assert len(rows) == 12, len(rows)
n = bad = 0
for r in rows:
    seed = ws.cell(r, col(hdr, 'seed')).value
    if isinstance(seed, str):
        for c in hdr:
            if c in SP.index and c not in ('dataset', 'crop', 'layer', 'seed', 'main_split'):
                v = ws.cell(r, col(hdr, c)).value; e = int(SP[c]) if c == 'n_heldout_lines' else str(SP[c])
                n += 1; bad += (str(v) != str(e))
        print('spread row:', {c: ws.cell(r, col(hdr, c)).value for c in ('seed', 'rho_ED_R2', 'A1_slope', 'coverage_pooled', 'median_r') if c in hdr})
        continue
    b = B[B.seed == seed].iloc[0]
    for c in hdr:
        if c in ('dataset', 'crop', 'layer', 'seed', 'main_split') or c not in b.index:
            continue
        v = ws.cell(r, col(hdr, c)).value; e = b[c]
        if isinstance(e, str) or v is None or (isinstance(e, float) and np.isnan(e)):
            ok = (v is None and (e is None or (isinstance(e, float) and np.isnan(e)))) or str(v) == str(e)
        else:
            ok = abs(float(v) - float(e)) <= 1e-9 * max(1.0, abs(float(e)))
        n += 1; bad += (not ok)
        if not ok: print('MISMATCH', seed, c, v, e)
    assert ws.cell(r, col(hdr, 'main_split')).value is (seed == 20261120), (seed, ws.cell(r, col(hdr, 'main_split')).value)
ms = [ws.cell(r, col(hdr, 'main_split')).value for r in data]
assert all(isinstance(x, bool) for x in ms), set(map(type, ms))
print('S5b IPK TOOL cells checked', n, 'mismatches', bad, '| main_split booleans in all', len(data), 'S5b rows')
