# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 3 (enzyme-locus audit, 2026-12-08):
 S18j  exact permutation P (all labelings), CYP79F1/F2 one test (same three RIPR genes), BH/Holm over 13 distinct tests, random-gene null
 S18l  regulator gene sets as used (Compara orthologues of MYB28/MYB29 and MYB34/MYB51; MYB76 and MYB122 have none)
 S18c  Compara-only coverage 36 genes (was 37)
 S19m/S19o/S19p  Rice210 rows on the published bin map (Yu et al. 2011, MSU6.1 -> IRGSP-1.0)
 S20b  note on the BH scope; units rows of S18 and S19."""
import openpyxl, re, sys, json, numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, R4 = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())

def rebuild_block(ws, code, new_title, new_hdr, rows, why):
    """replace header + data rows of one sub-table (title row kept, text replaced); shifts the rows below"""
    t, h, hdr, data = find_sub(ws, code)
    old_n = len(data); first = h
    ws.delete_rows(h, 1 + old_n)
    ws.insert_rows(h, 1 + len(rows))
    for j, v in enumerate(new_hdr, start=1): ws.cell(h, j).value = v
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r, start=1):
            ws.cell(h + i, j).value = None if (isinstance(v, float) and np.isnan(v)) else v
    LOG.append(dict(sheet=ws.title, cell=f'{code} rows {h}-{h + len(rows)}', old=f'{old_n} rows, header {hdr}', new=f'{len(rows)} rows, header {new_hdr}', why=why))
    setv(ws, t, 1, new_title, why=why)

# ---------------- S18j
ws = wb['S18']; t, h, hdr, data = find_sub(ws, 'S18j')
old = pd.DataFrame([[ws.cell(r, c).value for c in range(1, len(hdr) + 1)] for r in data], columns=hdr)
X = pd.read_csv(f'{R4}/canola_A5_exact.csv'); X = X[X.status == 'ok'].set_index('gene')
H = ['pair', 'gene', 'agi', 'n_ripr_members', 'n_expected', 'n_other', 'observed_rank_diff', 'mean_rank_expected', 'mean_rank_other', 'n_labelings',
     'p_exact_two_sided', 'p_min_possible', 'q_BH', 'p_Holm', 'sig_q05', 'p_random_genes_one_sided', 'q_BH_random_genes', 'direction_correct',
     'expected_compounds', 'other_compounds']
rows = []
for _, r in old.iterrows():
    g = r.gene
    if g == 'CYP79F2': continue
    e = X.loc[g]; agi = r.agi; gl = g
    if g == 'CYP79F1': gl = 'CYP79F1/F2'; agi = r.agi + ';' + old.loc[old.gene == 'CYP79F2', 'agi'].iloc[0]
    assert abs(float(e.observed_rank_diff) - float(r.observed_rank_diff)) < 1e-9
    rows.append([r.pair, gl, agi, int(e.n_members), int(r.n_expected), int(r.n_other), float(r.observed_rank_diff), float(r.mean_rank_expected), float(r.mean_rank_other),
                 int(e.n_labelings), float(e.p_exact), float(e.p_min_possible), float(e.q_BH), float(e.p_Holm), str(bool(e.q_BH < 0.05)),
                 float(e.p_random_genes), float(e.q_BH_random_genes), r.direction_correct, r.expected_compounds, r.other_compounds])
rebuild_block(ws, 'S18j', 'S18j | Enzyme-product checks; CYP79F1 and CYP79F2 map to the same three RIPR genes and form one test (n = 13 rows)', H, rows, 'enzyme audit M1, M2, M3')
# ---------------- S18l regulator sets as used
t, h, hdr, data = find_sub(ws, 'S18l'); c = col(hdr, 'regulator_gene_set')
for r in data:
    v = ws.cell(r, c).value
    if v == 'MYB28;MYB29;MYB76': setv(ws, r, c, 'MYB28;MYB29', old=v, why='enzyme audit minor 7: MYB76 has no Compara orthologue in RIPR')
    elif v == 'MYB34;MYB51;MYB122': setv(ws, r, c, 'MYB34;MYB51', old=v, why='enzyme audit minor 7: MYB122 has no RIPR orthologue')
    else: raise SystemExit(f'unexpected regulator set {v}')
# ---------------- S18c Compara-only coverage
t, h, hdr, data = find_sub(ws, 'S18c')
setv(ws, data[0], col(hdr, 'genes_with_ge1_member_of_44'), 36, old=37, why='enzyme audit minor 8: 36 genes have an L1_compara member in S18a')
# units row S18
replace_in(ws, 2, 1, 'p_perm_two_sided: permutation P', 'p_exact_two_sided: exact two-sided permutation P over all assignments of the expected label among the compared compounds; p_min_possible: smallest attainable P; q_BH, p_Holm: Benjamini-Hochberg q and Holm-adjusted P over the 13 distinct gene sets; p_random_genes_one_sided: share of 10,000 random sets of expressed genes of the same size with a rank difference at least as large (one-sided), q_BH_random_genes its BH q', why='S18j columns')

# ---------------- S19m
ws = wb['S19']; t, h, hdr, data = find_sub(ws, 'S19m')
V = pd.read_csv(f'{R4}/R4_rice_validated_positive_controls_Rice210_binmap.csv')
H = ['metabolite', 'gene', 'rice210_feature', 'rice210_name', 'n_loci', 'lead_bin_interval_Mb', 'nearest_locus_same_chr_Mb', 'gene_within_locus_span']
old = pd.DataFrame([[ws.cell(r, c).value for c in range(1, len(hdr) + 1)] for r in data], columns=hdr)
rows = []
for _, r in old.iterrows():
    v = V[V.gene == r.gene].iloc[0]
    if v.rice210_feature == 'not measured':
        rows.append([r.metabolite, r.gene, 'not measured', None, None, None, None, None]); continue
    assert v.rice210_feature == r.rice210_feature
    n = int(v.n_loci); span = v.nearest_locus_span_same_chr_Mb
    rows.append([r.metabolite, r.gene, r.rice210_feature, r.rice210_name, n, (v.loci if n else None),
                 (round(float(v.nearest_locus_same_chr_Mb), 6) if n else None), (str(bool(span == 0)) if n else None)])
rebuild_block(ws, 'S19m', 'S19m | Rice210: the same positive-control enzymes and the association loci of their products, on the published bin map (n = 7 rows)', H, rows, 'enzyme audit B1')
# ---------------- S19o Rice210 rows
t, h, hdr, data = find_sub(ws, 'S19o')
R = pd.read_csv(f'{R4}/R4_Rice210G_proximity_binmap.csv'); ES = {'D': 'direct enzymes', 'P': 'pathway enzymes', 'F': 'enzyme family (specialised)'}
ri = [r for r in data if str(ws.cell(r, 1).value).startswith('Rice210 G bins')]
assert len(ri) == 9
for r in ri:
    lab = ws.cell(r, 1).value; es = ws.cell(r, 2).value; W = ws.cell(r, 3).value
    s = {v: k for k, v in ES.items()}[es]; x = R[(R.set == s) & (R.W_kb == W)].iloc[0]
    vals = dict(population_and_set_source=lab + ' (published bin map)', n_features=int(x.n_features), n_metabolite_hit=int(x.n_hit), obs_metabolite_hit_share=float(x.obs_hit),
                null_metabolite_genome_shift_mean=float(x.null_jointshift_mean), p_metabolite_genome_shift_sensitivity=float(x.p_jointshift), n_clusters=int(x.n_clusters),
                n_cluster_hit=int(x.n_cluster_hit), obs_cluster_hit=float(x.obs_cluster_hit), null_cluster_shift_mean=float(x.null_cluster_shift_mean),
                null_cluster_shift_q025=float(x.null_cluster_shift_q025), null_cluster_shift_q975=float(x.null_cluster_shift_q975), p_cluster_genome_shift_primary=float(x.p_cluster_shift),
                null_cluster_othercompound_mean=float(x.null_cluster_othercompound_mean), null_cluster_othercompound_q975=float(x.null_cluster_othercompound_q975),
                p_cluster_other_compound=float(x.p_cluster_othercompound), hit_features=(x.hit_features if isinstance(x.hit_features, str) else None))
    for k, v in vals.items(): setv(ws, r, col(hdr, k), v, why='enzyme audit B1: Rice210 loci on the published bin map')
# ---------------- S19p Rice210 rows -> physical distance classes
t, h, hdr, data = find_sub(ws, 'S19p')
ri = [r for r in data if str(ws.cell(r, col(hdr, 'dataset')).value).startswith('Rice210')]
assert len(ri) == 11 and ri == list(range(ri[0], ri[0] + 11)) and ri[-1] == data[-1]
LD = pd.read_csv(f'{R4}/R4_LD_decay_Rice210_binmap.csv')
ws.delete_rows(ri[0], 11); ws.insert_rows(ri[0], len(LD))
for i, x in enumerate(LD.itertuples()):
    for k, v in dict(d_lo_kb=x.d_lo_kb, d_hi_kb=x.d_hi_kb, d_mid_kb=x.d_mid_kb, mean_r2=x.mean_r2, n_pairs=int(x.n_pairs), dataset=x.dataset, lag_bins=None).items():
        ws.cell(ri[0] + i, col(hdr, k)).value = v
LOG.append(dict(sheet='S19', cell=f'S19p rows {ri[0]}-{ri[0] + len(LD) - 1}', old='11 Rice210 rows by bin lag (0.2305 Mb/bin assumed)', new=f'{len(LD)} Rice210 rows by physical distance between bin midpoints', why='enzyme audit B1'))
t, h, hdr, data = find_sub(ws, 'S19p'); title_n(ws, t, len(data))
# units row S19: approximate bin positions
u = ws.cell(2, 1).value
for o, n_ in [('0.2305 Mb per bin', 'bin map of Yu et al. 2011 (PLoS ONE, Table S2) lifted from MSU6.1 to IRGSP-1.0'), ('approx. 0.2305 Mb/bin', 'bin map of Yu et al. 2011')]:
    if isinstance(u, str) and o in u: replace_in(ws, 2, 1, o, n_, why='enzyme audit B1'); u = ws.cell(2, 1).value
# ---------------- S20b BH scope
ws = wb['S20']; t, h, hdr, data = find_sub(ws, 'S20b')
cur = ws.cell(t, 1).value
setv(ws, t, 1, cur.replace('GO enrichment of the recurrent RIPR genes', 'GO enrichment of the recurrent RIPR genes; q_value_BH corrected over the 13 GO terms annotated to at least two of the 10 annotated foreground genes'), why='enzyme audit M5')
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-3 changes', len(LOG))
