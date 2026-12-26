# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 5b: table captions for S18, S19 and S21 made identical to the list in the manuscript and the Supplementary
Figure Legends file (data review m25); S5 is synchronised after the held-out rerun."""
import openpyxl, re, sys, json
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP = sys.argv[1:4]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
NEW = {'S18': 'Canola glucosinolate annotation, pathway-gene coverage, pathway-versus-random results for aliphatic and indolic glucosinolates, enzyme–product checks and regulator controls.',
       'S19': 'Kernel segment statistics under random and genetic splits, large-effect loci, locus concentration, locus–enzyme proximity in rice, linkage-disequilibrium decay and cross-crop conditions.',
       'S21': 'Per-metabolite production models for rice and canola and maize model cards: r, R², interquartile ranges, selected family, interval width and coverage.'}
ws = wb['README']
for r in range(8, ws.max_row + 1):
    v = ws.cell(r, 1).value
    if isinstance(v, str) and v.split()[-1] in NEW:
        setv(ws, r, 3, NEW[v.split()[-1]], why='data review m25: caption as in the manuscript list')
for k, cap in NEW.items():
    s = wb[k]; cur = s.cell(1, 1).value
    assert cur.startswith(f'Supplementary Table {k} | '), cur
    setv(s, 1, 1, f'Supplementary Table {k} | {cap}', old=cur, why='data review m25')
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-5b changes', len(LOG))
