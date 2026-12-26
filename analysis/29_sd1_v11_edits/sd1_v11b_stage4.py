# -*- coding: utf-8 -*-
"""SD1 v1.1b stage 4 (data review m1, m3, m11, m13):
 S9e   IPK row from the final model panel (ENET from the 2026-11-25 rerun, as S9d/S9g): 15/64 = 0.234, fold level 0.250
 S23n  two empty rows removed; AMP/RIPR row labelled
 S17e  rice_seed_S1 explained (Rice210 seed metabolites, supplementary analysis S1 of the class-matching protocol)
 units rows of S6, S8, S9, S14, S21: undefined columns and the candidate rules A/B (T-gain rule) defined
 S21c  pre_KRR_r / pre_KRR_R2 (rice medians before kernel ridge regression joined the candidate set; not used anywhere) removed"""
import openpyxl, re, sys, json, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script; sd1_helpers.py is read from here
SRC, DST, LOGP, S9E = sys.argv[1:5]
wb = openpyxl.load_workbook(SRC); LOG = []
exec(open(os.path.join(HERE, 'sd1_helpers.py')).read())
# ---- S9e IPK row
ws = wb['S9']; t, h, hdr, data = find_sub(ws, 'S9e')
x = pd.read_csv(S9E); f = x[(x.unit == 'IPK_canola_G') & (x['mode'] == 'final')].iloc[0]; s = x[(x.unit == 'IPK_canola_G') & (x['mode'] == 'stored')].iloc[0]
r = [rr for rr in data if ws.cell(rr, 1).value == 'IPK_canola_G'][0]
assert ws.cell(r, col(hdr, 'krr_best_of6_n')).value == int(s.krr_best_of6_n)
setv(ws, r, col(hdr, 'krr_best_of6_n'), int(f.krr_best_of6_n), old=13, why='m1: final panel (ENET rerun) as in S9d/S9g')
setv(ws, r, col(hdr, 'krr_best_of6_share'), round(float(f.krr_best_of6_share), 4), why='m1')
setv(ws, r, col(hdr, 'krr_best_share_fold_level'), round(float(f.krr_best_share_fold_level), 4), why='m1')
for rr in data:  # the other three units are unchanged in the final panel (checked)
    u = ws.cell(rr, 1).value; ff = x[(x.unit == u) & (x['mode'] == 'final')].iloc[0]
    assert ws.cell(rr, col(hdr, 'krr_best_of6_n')).value == int(ff.krr_best_of6_n), u
    assert abs(ws.cell(rr, col(hdr, 'krr_median_diff_vs_LIN_pooled')).value - round(float(ff.krr_median_diff_vs_LIN_pooled), 4)) < 1e-4, u
cur = ws.cell(t, 1).value
setv(ws, t, 1, cur.replace('KRR versus linear models in HZAU: admission rule', 'KRR versus linear models: admission rule in the four G-only rice and canola units, from the final model panel (ENET from the rerun in Rice210 and IPK, as in S9d)'), why='m1')
# ---- S23n
ws = wb['S23']; t, h, hdr, data = find_sub(ws, 'S23n')
empty = [rr for rr in data if all(ws.cell(rr, c).value is None for c in (4, 5, 6))]
assert len(empty) == 2, empty
for rr in sorted(empty, reverse=True):
    LOG.append(dict(sheet='S23', cell=f'row {rr}', old=[ws.cell(rr, c).value for c in range(1, 7)], new='deleted (empty row)', why='m13'))
    ws.delete_rows(rr, 1)
t, h, hdr, data = find_sub(ws, 'S23n')
for rr in data:
    if ws.cell(rr, col(hdr, 'r')).value == 'Pearson r within target group':
        setv(ws, rr, col(hdr, 'R2'), 'not applicable: these statements are made in r (Supplementary Table S23m)', old=None, why='m13')
title_n(ws, t, len(data))
# ---- S17e
ws = wb['S17']; t, h, hdr, data = find_sub(ws, 'S17e')
cur = ws.cell(t, 1).value
new = cur.replace('Class-matched association with GO function sets (CUBIC leaf, rice);',
                  'Class-matched association with GO function sets (CUBIC leaf, rice); rice_seed_S1: Rice210 seed metabolites against the flag-leaf transcriptome (supplementary analysis S1 of the class-matching protocol; D_bal -0.0037, p 0.99);')
assert new != cur; setv(ws, t, 1, new, why='m11')
# ---- units rows
def add_units(sh, text, why):
    w = wb[sh]; cur = w.cell(2, 1).value.rstrip(); sep = '' if cur.endswith(';') else ';'
    setv(w, 2, 1, cur + sep + ' ' + text, why=why)
add_units('S6', 's1: largest-locus term of candidate rule A, largest_locus_share / h2 (s1_raw_ratio) capped at 1 (s1_clipped True when capped); s1_alternative_top1: largest-locus share from the top-1 marker of the alternative scan (sensitivity); class3: primary, secondary (specialised) or unannotated; primary, specialised_pathway: 1 for primary or specialised-pathway metabolites; T_design and matched: T measured in the tissue and stage of the metabolite (matched = 1) or not (0); in_largest_locus_rule_fit, in_T_gain_rule_fit: metabolite used to fit candidate rule A (E_D + s1) or candidate rule B (T-gain rule); rules A and B were pre-specified alternatives to A0/A1 in the validation analysis and are not used in the main text; T-gain rule: prediction of Y_T from the metabolite class and tissue matching, fitted on the other training datasets (reduced: intercept and class term only, where matching is not identifiable).', 'm3')
add_units('S8', 'requested: dataset among the 13 specified for the triage analysis (False for the three Goodman 282 datasets, added afterwards); n_boot_valid: valid bootstrap resamples out of 2,000 (0 where no interval was computed).', 'm3')
add_units('S9', 'frac_best_beats_lin: share of metabolites for which the best of ENET, RF, GBM, KRR and MLP exceeded LIN by at least 0.02 in R2.', 'm3')
add_units('S14', 'T_minus_G_point: mean over the five draws of the median per-metabolite difference R2(LIN-T) - R2(LIN-G), with its 95% interval (T_minus_G_ci_lo/hi); T-gain rule (S14f): candidate rule B, see Supplementary Table S6.', 'm3')
add_units('S4', 'T-gain rule: candidate rule B for the transcriptome gain, see Supplementary Table S6 (not used in the main text).', 'm3')
add_units('S21', 'S21c: manuscript_*: medians as printed in the manuscript; final_cards_*: medians of the final model cards; equal_*: whether the two agree after rounding; final_*_4dp: the same medians to four decimals.', 'm3')
# ---- S21c: remove pre_KRR columns within the sub-table (shift the columns to their right)
ws = wb['S21']; t, h, hdr, data = find_sub(ws, 'S21c')
c1, c2 = col(hdr, 'pre_KRR_r'), col(hdr, 'pre_KRR_R2'); assert c2 == c1 + 1
last = len(hdr)
for rr in [h] + data:
    vals = [ws.cell(rr, c).value for c in range(1, last + 1)]
    new = vals[:c1 - 1] + vals[c2:]
    for c in range(1, last + 1): ws.cell(rr, c).value = new[c - 1] if c - 1 < len(new) else None
LOG.append(dict(sheet='S21', cell='S21c columns', old='pre_KRR_r, pre_KRR_R2', new='removed (rice medians before KRR joined the candidate set; not used)', why='m3'))
json.dump(LOG, open(LOGP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
wb.save(DST); print('stage-4 changes', len(LOG))
