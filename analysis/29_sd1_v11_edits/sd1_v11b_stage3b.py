# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 3b: S19q rows for canola RIPR and Rice210 after the enzyme-locus audit (same texts as Source Data S109/S108)."""
import openpyxl, re, sys, json, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP = sys.argv[1:4]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
NEW = {
 'Canola RIPR leaf': dict(large_effect_enzyme_alleles=('yes by T: CYP79F1/F2, CYP79B2/B3, CYP83B1 enzyme-product checks', 'yes by T: CYP79F1/F2, CYP79B2, CYP79B3 enzyme-product checks'),
                          outcome=('holds (13/14 pairs, 5 p<0.05; aliphatic +0.073, p 0.005)', 'holds (12/13 gene sets, 3 with BH q<0.05; aliphatic +0.073, p 0.005)')),
 'Rice Rice210 flag leaf': dict(LD_half_decay_kb=(2600, 2089), localisation_route=('bins (approx. positions); T microarray', 'bins (published bin map); T microarray'),
                          large_effect_enzyme_alleles=('few segregate: 1/6 validated-enzyme compounds has a locus (SHT1, 0.29 Mb)', 'few segregate: 2/6 validated-enzyme compounds have a locus at the enzyme (Os01g53460 within the lead bins; OsSHT1 within the locus span, 1.3 Mb from the lead bin)'),
                          condition_localisation=('no (LD ~2.6 Mb; mQTL CI median 0.81 Mb)', 'no (LD ~2.1 Mb; mQTL CI median 0.81 Mb)'),
                          outcome=('not supported', 'partial: within 1 Mb, direct 3/14 and pathway 5/8 locus clusters (genome-shift p 0.008, 0.003); not specific (other-compound p 0.12, 0.15)'))}
ws = wb['S19']; t, h, hdr, data = find_sub(ws, 'S19q')
for r in data:
    ds = ws.cell(r, 1).value
    for k, (o, n) in NEW.get(ds, {}).items(): setv(ws, r, col(hdr, k), n, old=o, why='enzyme audit B1/M1-M3')
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-3b changes', len(LOG))
