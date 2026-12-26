# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 7b (2026-12-09): items of the final review (text and SD1).
M1: S19a known_genes follows S19c (m6 of stage 6b): each segment lists the S19c genes assigned to it (sorted, ';'-joined);
    four segments change (chr1_s01, chr1_s05, chr2_s04, chr2_s15; 18 rows each).
minor 8: S18f and S18i sub-table titles say 'indolic', as the table caption.
minor 6-7: README 'Data rows' = sum of the data rows of the sub-tables; README sub-table list = the sub-table titles (without the
    row count)."""
import openpyxl, re, sys, json
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
from collections import defaultdict
SRC, DST, LOGP = sys.argv[1:4]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
# ---- M1
ws = wb['S19']
t, h, hdr, data = find_sub(ws, 'S19c')
genes = defaultdict(list)
for r in data:
    genes[ws.cell(r, col(hdr, 'seg_id')).value].append(ws.cell(r, col(hdr, 'symbol')).value)
t, h, hdr, data = find_sub(ws, 'S19a')
kc, sc = col(hdr, 'known_genes'), col(hdr, 'seg_id')
changed = set()
for r in data:
    seg = ws.cell(r, sc).value
    new = ';'.join(sorted(genes[seg])) if seg in genes else None
    old = ws.cell(r, kc).value
    if new != old:
        setv(ws, r, kc, new, why='final review M1: S19a known_genes as assigned in S19c (nearest lifted marker, stage 6b)'); changed.add(seg)
assert changed == {'chr1_s01', 'chr1_s05', 'chr2_s04', 'chr2_s15'}, changed
# ---- minor 8
ws = wb['S18']
for code in ('S18f', 'S18i'):
    t, h, hdr, data = find_sub(ws, code)
    replace_in(ws, t, 1, 'aliphatic and indole', 'aliphatic and indolic', why='final review minor 8: indolic, as the table caption')
# ---- minor 6-7: README rows and sub-table list
wr = wb['README']
for r in range(1, wr.max_row + 1):
    code = wr.cell(r, 2).value
    if not (isinstance(code, str) and re.match(r'S\d+$', code) and code in wb.sheetnames):
        continue
    ws = wb[code]
    titles = [c.value for (c,) in ws.iter_rows(min_col=1, max_col=1) if isinstance(c.value, str) and re.match(re.escape(code) + r'[a-z]+ \| ', c.value)]
    items = []
    n = 0
    for tt in titles:
        sub = tt.split(' | ', 1)[0]
        m = re.search(r' \(n = [\d,]+ rows?\)', tt)
        items.append(sub + ': ' + tt.split(' | ', 1)[1][:m.start() - len(sub) - 3] if m else tt.replace(' | ', ': ', 1))
        n += len(find_sub(ws, sub)[3])
    built = '; '.join(items)
    if wr.cell(r, 4).value != built:
        setv(wr, r, 4, built, why='final review minor 7: README sub-table list as the sub-table titles')
    if wr.cell(r, 6).value != n:
        setv(wr, r, 6, n, why='final review minor 6: README data rows = sum of the sub-table rows')
wb.save(DST)
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print('changes', len(LOG))
