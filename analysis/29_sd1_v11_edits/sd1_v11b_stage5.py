# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 5 (2026-12-08, after the Fable check of the R4 redo and the data-review rounding items):
 S19o  Rice210 rows from 10,000 genome shifts and other-compound permutations (check minor 3); six 'KEGG exact only' rows (check major 1);
       source note with the direct-enzyme hits and the MYB gene in the cyanidin 3-O-glucoside lead interval (check minor 1)
 S19q  Rice210 and canola RIPR outcomes (check minor 11); S19 units row (shift counts, lead-bin interval)
 S9g   MLP optimism lower bound +0.006; S14d IPK G+T gain upper bound 0.146; S21b HZAU leaf KRR upper bound -0.00005 (data review m20)
 README version line (data review M1) and S19 data-row count."""
import openpyxl, re, sys, json, numpy as np, pandas as pd, glob
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, R4 = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())

def rebuild_block(ws, code, new_title, new_hdr, rows, why):
    t, h, hdr, data = find_sub(ws, code)
    old_n = len(data)
    ws.delete_rows(h, 1 + old_n); ws.insert_rows(h, 1 + len(rows))
    for j, v in enumerate(new_hdr, start=1): ws.cell(h, j).value = v
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r, start=1):
            ws.cell(h + i, j).value = None if (isinstance(v, float) and np.isnan(v)) else v
    LOG.append(dict(sheet=ws.title, cell=f'{code} rows {h}-{h + len(rows)}', old=f'{old_n} rows', new=f'{len(rows)} rows', why=why))
    setv(ws, t, 1, new_title, why=why)

def n_data_rows(ws):
    n = 0
    for row in ws.iter_rows(min_col=1, max_col=1):
        c = row[0]
        if isinstance(c.value, str) and re.match(r'S\d+[a-z]+ \| ', c.value):
            n += len(find_sub(ws, c.value.split(' | ')[0])[3])
    return n

# ---------------- S19o
ws = wb['S19']; n19_before = n_data_rows(ws)
t, h, hdr, data = find_sub(ws, 'S19o')
old = pd.DataFrame([[ws.cell(r, c).value for c in range(1, len(hdr) + 1)] for r in data], columns=hdr)
A = pd.read_csv(f'{R4}/R4_Rice210G_proximity_binmap_B10k.csv'); E = pd.read_csv(f'{R4}/R4_Rice210G_proximity_binmap_B10k_exactonly.csv')
ES = {'D': 'direct enzymes', 'P': 'pathway enzymes', 'F': 'enzyme family (specialised)'}
def row_of(x):
    return [x.label + ' (published bin map)', ES[x.set], int(x.W_kb), int(x.n_features), int(x.n_hit), float(x.obs_hit), float(x.null_jointshift_mean), float(x.p_jointshift),
            int(x.n_clusters), int(x.n_cluster_hit), float(x.obs_cluster_hit), float(x.null_cluster_shift_mean), float(x.null_cluster_shift_q025), float(x.null_cluster_shift_q975),
            float(x.p_cluster_shift), float(x.null_cluster_othercompound_mean), float(x.null_cluster_othercompound_q975), float(x.p_cluster_othercompound),
            (x.hit_features if isinstance(x.hit_features, str) else None)]
rice_old = old[old.population_and_set_source.str.startswith('Rice210')]
assert len(rice_old) == 9
rows = []
for _, x in A.iterrows():
    o = rice_old[(rice_old.enzyme_set == ES[x.set]) & (rice_old.W_kb == x.W_kb)].iloc[0]
    assert o.population_and_set_source == x.label + ' (published bin map)'
    for c in ['n_features', 'n_metabolite_hit', 'n_clusters', 'n_cluster_hit']:
        assert int(o[c]) == int(x[{'n_metabolite_hit': 'n_hit'}.get(c, c)]), c
    rows.append(row_of(x))
for _, x in E.iterrows(): rows.append(row_of(x))
flag = old[~old.population_and_set_source.str.startswith('Rice210')]
assert len(flag) == 6
rows += [list(r) for _, r in flag.iterrows()]
rebuild_block(ws, 'S19o', 'S19o | Rice210 genotype bins and the rice flag-leaf panel: proximity of association loci or QTL leads to enzyme genes (n = 21 rows)', hdr, rows,
              'R4 check minor 3 (10,000 shifts) and major 1 (exact-only rows)')
t, h, hdr, data = find_sub(ws, 'S19o')
src_old = ws.cell(t + 1, 1).value
assert src_old.startswith('Source:')
src_new = (src_old.rstrip() + ' Rice210: 10,000 joint genome shifts and 10,000 permutations among locus clusters; windows around the lead-bin interval (the lead bin and bins tied with it); '
           "in the 'KEGG exact+aglycone' rows flavonoid glycosides were mapped through their aglycones for both the pathway and the direct-enzyme sets, and the 'KEGG exact only' rows use exact compound matches. "
           'Direct-enzyme hits within 1 Mb: cyanidin 3-O-glucoside (chr06, lead interval 5.24-5.36 Mb), LOC_Os06g09240 (anthocyanidin 3-O-glucosyltransferase, MSU7 annotation), 0.6 Mb outside the lead interval, '
           'which contains the MYB transcription factor LOC_Os06g10350 (5.32 Mb); luteolin 5-O-hexoside (chr08, 3.12-3.18 Mb), LOC_Os08g06100 (O-methyltransferase); '
           'five C-glycosyl flavones (chr10 locus), LOC_Os10g16974 and LOC_Os10g17260 (cytochrome P450s).')
setv(ws, t + 1, 1, src_new, old=src_old, why='R4 check minor 1, minor 3, major 1')
# S19 units row
u = ws.cell(2, 1).value
for o, n_ in [('W_kb: window around the lead marker;', 'W_kb: window around the lead marker (Rice210: around the lead-bin interval);'),
              ('share of 1,000 joint circular shifts of all loci within each chromosome', 'share of 1,000 (Rice210 rows of S19o: 10,000) joint circular shifts of all loci within each chromosome'),
              ('p_cluster_other_compound: 1,000 permutations of enzyme sets among locus clusters', 'p_cluster_other_compound: 1,000 (Rice210 rows of S19o: 10,000) permutations of enzyme sets among locus clusters')]:
    replace_in(ws, 2, 1, o, n_, why='R4 check minor 3, minor 8'); 
# ---------------- S19q
t, h, hdr, data = find_sub(ws, 'S19q'); co = col(hdr, 'outcome')
for r in data:
    ds = ws.cell(r, 1).value
    if ds == 'Canola RIPR leaf':
        setv(ws, r, co, 'partial (12/13 gene sets in the expected direction, 3 with BH q<0.05; against random expressed genes only CYP79F1/F2, p 0.0003; aliphatic +0.073, p 0.005)',
             old='holds (12/13 gene sets, 3 with BH q<0.05; aliphatic +0.073, p 0.005)', why='R4 check minor 11')
    if ds == 'Rice Rice210 flag leaf':
        setv(ws, r, co, 'partial: within 1 Mb, direct 3/14 and pathway 5/8 locus clusters with flavonoid glycosides mapped through their aglycones (genome-shift p 0.009, 0.004; exact mapping only 1/4 and 2/4, p 0.26, 0.15); not specific (other-compound p 0.11, 0.15)',
             old='partial: within 1 Mb, direct 3/14 and pathway 5/8 locus clusters (genome-shift p 0.008, 0.003); not specific (other-compound p 0.12, 0.15)', why='R4 check minor 3, major 1')
n19_after = n_data_rows(ws); assert n19_after == n19_before + 6, (n19_before, n19_after)
# ---------------- m20 rounding
ws = wb['S9']; t, h, hdr, data = find_sub(ws, 'S9g')
r_ = [r for r in data if ws.cell(r, 1).value == '11 units' and ws.cell(r, 2).value == 'MLP']; assert len(r_) == 1
setv(ws, r_[0], col(hdr, 'R2'), '+0.006 to +0.032', old='+0.007 to +0.032', why='data review m20 (lower bound 0.00649)')
ws = wb['S14']; t, h, hdr, data = find_sub(ws, 'S14d')
r_ = [r for r in data if ws.cell(r, 2).value == 'LIN-GT minus LIN-G' and str(ws.cell(r, 1).value).startswith('IPK')]; assert len(r_) == 1
setv(ws, r_[0], col(hdr, 'r'), '0.119 [0.104, 0.146]', old='0.119 [0.104, 0.147]', why='data review m20 (as S14j)')
ws = wb['S21']; t, h, hdr, data = find_sub(ws, 'S21b')
r_ = [r for r in data if ws.cell(r, 1).value == 'HZAU leaf/grain']; assert len(r_) == 1
replace_in(ws, r_[0], col(hdr, 'r'), 'leaf -0.0026 [-0.0064, -0.0000]', 'leaf -0.0026 [-0.0064, -0.00005]', why='data review m20 (as S9a)')
# ---------------- README
ws = wb['README']
for r in range(1, ws.max_row + 1):
    v = ws.cell(r, 1).value
    if v == 'Supplementary Table S19':
        hdr_r = [ws.cell(7, j).value for j in range(1, 8)]; cdr = hdr_r.index('Data rows') + 1
        cur = ws.cell(r, cdr).value
        setv(ws, r, cdr, str(int(cur) + 6) if isinstance(cur, str) else int(cur) + 6, old=cur, why='S19o: six exact-only rows')
v6 = ws.cell(6, 1).value
assert v6.endswith('all other tables unchanged.')
logs = []
for f in sorted(glob.glob(os.path.join(os.environ.get('SD1_LOG_DIR', os.path.join(HERE, 'out')), 'log_stage*.json'))): logs += json.load(open(f))
sheets = sorted({x['sheet'] for x in logs + LOG if re.match(r'^S\d+$', str(x['sheet']))}, key=lambda s: int(s[1:]))
setv(ws, 6, 1, v6[:-len('all other tables unchanged.')] +
     'after the independent audits of 2026-12-08, values, labels or notes were corrected in ' + ', '.join(sheets) +
     ' (among them S14a, whose HZAU rows now carry the v1.1 production-model r, and S18j, S19m and S19o-q, redone after the enzyme-locus audit); the other tables are as in version 1.0.',
     old=v6, why='data review M1: README version note')
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-5 changes', len(LOG)); print('sheets listed:', sheets)
