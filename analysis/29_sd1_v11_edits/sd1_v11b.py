# -*- coding: utf-8 -*-
"""SD1 v1.1 -> v1.1b: corrections from the 8 December data review and multiple-testing checks.
Every change is located by sub-table title and header, checked against its expected old value, and logged."""
import openpyxl, re, sys, json, numpy as np, pandas as pd
SRC, DST, LOGP = sys.argv[1], sys.argv[2], sys.argv[3]
wb = openpyxl.load_workbook(SRC)
LOG = []

def find_sub(ws, code):
    for row in ws.iter_rows(min_col=1, max_col=1):
        c = row[0]
        if isinstance(c.value, str) and re.match(re.escape(code) + r' \| ', c.value):
            t = c.row
            h = t + 1
            while isinstance(ws.cell(h, 1).value, str) and ws.cell(h, 1).value.startswith('Source'):
                h += 1
            hdr = []
            j = 1
            while ws.cell(h, j).value is not None:
                hdr.append(ws.cell(h, j).value); j += 1
            data = []
            k = h + 1
            while k <= ws.max_row and any(ws.cell(k, j).value is not None for j in range(1, len(hdr) + 1)):
                data.append(k); k += 1
            return t, h, hdr, data
    raise KeyError(code)

def setv(ws, r, c, new, old=None, why=''):
    cur = ws.cell(r, c).value
    if old is not None and cur != old:
        raise SystemExit(f'{ws.title}!{ws.cell(r, c).coordinate}: expected {old!r}, found {cur!r}')
    ws.cell(r, c).value = new
    LOG.append(dict(sheet=ws.title, cell=ws.cell(r, c).coordinate, old=cur, new=new, why=why))

def replace_in(ws, r, c, old_sub, new_sub, why=''):
    cur = ws.cell(r, c).value
    if not isinstance(cur, str) or cur.count(old_sub) != 1:
        raise SystemExit(f'{ws.title}!{ws.cell(r, c).coordinate}: substring not found once: {old_sub[:80]!r}')
    setv(ws, r, c, cur.replace(old_sub, new_sub), why=why)

def col(hdr, name):
    return hdr.index(name) + 1

def title_n(ws, t, n_new):
    cur = ws.cell(t, 1).value
    m = re.search(r'\(n = (\d+) rows\)', cur)
    setv(ws, t, 1, cur[:m.start()] + f'(n = {n_new} rows)' + cur[m.end():], why='row count in title')

# ---------------------------------------------------------------- inputs from v1.1 tables
def read_sub(code_sheet, code):
    ws = wb[code_sheet]; t, h, hdr, data = find_sub(ws, code)
    return pd.DataFrame([[ws.cell(r, j).value for j in range(1, len(hdr) + 1)] for r in data], columns=hdr)
S21a = read_sub('S21', 'S21a')
r11 = dict(zip(S21a.model_id, S21a.r_random)); R2_11 = dict(zip(S21a.model_id, S21a.R2_random))

# M1: S14a HZAU rows -> release v1.1 production r
ws = wb['S14']; t, h, hdr, data = find_sub(ws, 'S14a')
n_chg = 0
for r in data:
    ds = ws.cell(r, col(hdr, 'dataset')).value
    if str(ds).startswith('HZAU'):
        key = f"{ds}_{ws.cell(r, col(hdr, 'target_id')).value}"
        new = float(r11[key]); old = ws.cell(r, col(hdr, 'r')).value
        if old != new:
            ws.cell(r, col(hdr, 'r')).value = new; n_chg += 1
LOG.append(dict(sheet='S14', cell='S14a r (HZAU rows)', old='v1.0 production r', new=f'release v1.1 r_random from S21a ({n_chg} of 1677 values changed)', why='data review M1'))
replace_in(ws, t, 1, 'S14a | Per-metabolite r of G, T and G+T (random partitions)',
           'S14a | Per-metabolite r of G, T and G+T (random partitions; HZAU leaf and grain: the G-only production models of release v1.1, r averaged over the two repeats, as in S21a)', why='M1')

# M2: S18m -> Figure 5c v1.1 source data (S55)
s55 = pd.read_excel(sys.argv[4], sheet_name='S55_RIPR_glucosinolate_accuracy')
ws = wb['S18']; t, h, hdr, data = find_sub(ws, 'S18m')
assert list(s55.columns) == hdr, (list(s55.columns), hdr)
by = {r.target: r for r in s55.itertuples(index=False)}
for r in data:
    tg = ws.cell(r, col(hdr, 'target')).value
    src = by[tg]
    for j, name in enumerate(hdr, start=1):
        v = getattr(src, name)
        v = (bool(v) if isinstance(v, (bool, np.bool_)) else (float(v) if isinstance(v, (float, np.floating)) else (str(v) if v is not None else None)))
        if name == 'exceeds_q95':
            v = str(bool(v))
        if ws.cell(r, j).value != v:
            setv(ws, r, j, v, why='M2 S18m -> release v1.1 (Figure 5c source data S55)')

# M8: S10a rows 3 and 8
ws = wb['S10']; t, h, hdr, data = find_sub(ws, 'S10a')
rI, rR2, rR = col(hdr, 'item'), col(hdr, 'R2_result'), col(hdr, 'r_result')
row3 = data[2]; row8 = data[7]
setv(ws, row3, rI, 'Full sub-model vs reference (28 tests) [CUBIC leaf+kernel]',
     old='"never better than the simple reference model" (full sub-model vs reference, 28 tests) [CUBIC leaf+kernel]', why='M8; S12c')
setv(ws, row3, rR2, '1 improvement, 18 no clear change, 9 worse (28 tests)', old='0 improvements (28 tests)', why='M8; S12a, S12c')
setv(ws, row3, rR, '3 improvements in r (kernel amino acids 1, kernel fatty acids 2); 7 worse',
     old='3 improvements in r (kernel kernel amino acids 1, kernel fatty acids 2); 7 worse', why='typo')
setv(ws, row8, rI, 'IPK: most of 9 KRR-selected metabolites had R² ≤ 0 [IPK]', old='IPK: most of 6 KRR-selected metabolites had R² ≤ 0 [IPK]', why='M8; S21b, S21d (release v1.1)')
setv(ws, row8, rR2, '5 of 9 with R² ≤ 0', old='4 of 6 with R² ≤ 0', why='M8')
setv(ws, row8, rR, 'r ≤ 0 in 3 of 9; r values -0.05, -0.02, -0.01, 0.01, 0.08, 0.12, 0.13, 0.15, 0.23',
     old='r ≤ 0 in 2 of 6; r values -0.05, 0.06, 0.01, 0.23, -0.05, 0.15', why='M8; S21b last row')

# m2: S12c row 3 R2
ws = wb['S12']; t, h, hdr, data = find_sub(ws, 'S12c')
setv(ws, data[2], col(hdr, 'R2'), '+0.11', old='+0.10', why='m2: S12a median dR2 0.111 (S12b unique 0.1112)')

# Check 1: S17c statistic name
ws = wb['S17']; t, h, hdr, data = find_sub(ws, 'S17c')
setv(ws, data[0], col(hdr, 'statistic'), "Delta: median over the 48 compounds of (pathway R2 minus the compound's median random R2)",
     old='Delta (median pathway R2 minus median random R2)', why='Median of per-compound differences (-0.00557); the difference of medians would be -0.01153')

# BH: S18j q column
ws = wb['S18']; t, h, hdr, data = find_sub(ws, 'S18j')
P = np.array([ws.cell(r, col(hdr, 'p_perm_two_sided')).value for r in data], float)
m = len(P); o = np.argsort(P, kind='stable')
q = np.empty(m); q[o] = np.minimum(np.minimum.accumulate((P[o] * m / np.arange(1, m + 1))[::-1])[::-1], 1.0)
c0 = len(hdr)
setv(ws, h, c0 + 1, 'q_BH', why='Benjamini-Hochberg q across the 14 pairs (8 December revision)')
setv(ws, h, c0 + 2, 'sig_q05', why='q_BH < 0.05')
for r, qq in zip(data, q):
    ws.cell(r, c0 + 1).value = float(qq); ws.cell(r, c0 + 2).value = bool(qq < 0.05)
LOG.append(dict(sheet='S18', cell='S18j q_BH, sig_q05', old=None, new='; '.join(f'{x:.4f}' for x in q), why='BH; 5 significant (q 0.0135-0.0482)'))

# M7: S14c note
ws = wb['S14']; t, h, hdr, data = find_sub(ws, 'S14c')
replace_in(ws, t, 1, 'S14c | IPK dataset summary of the T decomposition',
           'S14c | IPK dataset summary of the T decomposition (h² columns from the grid REML of this analysis, the earlier within-fold estimator; the metabolite h² takes 40 distinct values and its median falls on the same grid point as the median gene h², 0.183; for comparison, the atlas h² of S6a has median 0.262 and the uniform expression-heritability estimator of S14i gives 0.27 for IPK genes)', why='M7')

# M6: S15h expression-heritability row
ws = wb['S15']; t, h, hdr, data = find_sub(ws, 'S15h')
hit = [r for r in data if ws.cell(r, col(hdr, 'layer_or_model')).value == 'h2 of expression']
assert len(hit) == 1, len(hit)
setv(ws, hit[0], col(hdr, 'layer_or_model'), 'expression h² of KEGG pathway genes, flavonoid core against other pathway genes (within-fold REML of the earlier analysis: flavonoid core, amino-acid and lipid pathway genes 0.26 each, all genes 0.22; the uniform estimator of S14i gives 0.21 for all Rice210 genes)', why='M6')

# m4: S13b
ws = wb['S13']; t, h, hdr, data = find_sub(ws, 'S13b')
r1 = data[0]
setv(ws, r1, col(hdr, 'dataset'), 'CUBIC leaf and kernel', old='CUBIC leaf', why='m4: units include kernel')
setv(ws, r1, col(hdr, 'layer_or_model'), "25 model families: Spearman ρ between inner-loop loss and outer-fold R² across units within each outer fold; median over the 238 outer folds", old='25 model families', why='m4')
setv(ws, r1, col(hdr, 'R2'), 'ρ −0.06; 46% of folds with opposite sign', old='−0.06; 46% opposite', why='m4: value is a Spearman ρ')
setv(ws, r1, col(hdr, 'n_targets'), '3,682 units in 238 outer folds', old=3682, why='m4')
if len(data) > 1 and all(ws.cell(data[1], j).value in (None,) for j in (col(hdr, 'R2'), col(hdr, 'r'))):
    ws.delete_rows(data[1], 1); LOG.append(dict(sheet='S13', cell=f'row {data[1]}', old='empty second row of S13b', new='deleted', why='m4'))
    title_n(ws, t, 1)

# m9: S11b labels (G+T vs G) from S11a
ws = wb['S11']; t, h, hdr, data = find_sub(ws, 'S11b')
print('S11b rows 1-2 r:', ws.cell(data[0], col(hdr, 'r')).value, '|', ws.cell(data[1], col(hdr, 'r')).value)

# m10: S15 units
ws = wb['S15']
replace_in(ws, 2, 1, 'class3: primary / specialised / unannotated', 'class3: primary / secondary (specialised) / unannotated', why='m10')
# m7: S8 units
ws = wb['S8']
replace_in(ws, 2, 1, 'gain_*: gain in median r;', 'gain_diff_of_medians: difference of the median r values; gain_median_paired: median of the per-metabolite paired differences; other gain_*: gain in median r;', why='m7')
# m8: S21 units
ws = wb['S21']
replace_in(ws, 2, 1, 'interval_coverage_90: fraction of training-line out-of-fold values inside the interval;',
           'interval_coverage_90: rice, mean coverage over 200 random 80/20 calibration/check splits of the pooled out-of-fold residuals; canola, coverage of each outer fold by the half-width calibrated on the other folds (CV+); Supplementary Methods 8;', why='m8')
replace_in(ws, 2, 1, 'IQR: interquartile range over metabolites given as [q25, q75];',
           "IQR: interquartile range over metabolites given as [q25, q75]; rice model-card bounds R2_lo/R2_hi and r_lo/r_hi are the lower and higher of the two repeats (not confidence intervals); canola bounds are 95% bootstrap intervals over lines (B = 2,000);", why='recheck2: rice card bounds are the range of two repeats')
# m5: S5 units
ws = wb['S5']
cur = ws.cell(2, 1).value
setv(ws, 2, 1, cur.rstrip() + ' S5b summary rows give the median and [minimum, maximum] over splits, not a 95% interval. Values in S5a and S5c are rounded to four decimals.', why='m5, held-out audit minor 8')
# m14: S24b title
ws = wb['S24']; t, h, hdr, data = find_sub(ws, 'S24b')
replace_in(ws, t, 1, 'against the distance-matched null', 'against a null of 1,000 random genes per record on the same chromosome', why='m14')
# m15: README
ws = wb['README']
replace_in(ws, 3, 1, ' The same tables are provided as one CSV file per table.', '', why='m15: no CSV files in this version')

json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST)
print('changes', len(LOG))
