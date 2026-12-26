"""Stage 1: assemble the per-metabolite training table from results already computed.
Light PC work only (reads existing tables, no model fitting). Rows of the unpublished dataset are skipped at read time.
Held-out validation populations (Goodman 282, Matsuda 2015, HZAU 505 canola, Katz 2021) are never opened.
M_e and E_D are merged later from the lane job output (expectation_me.json)."""
import os, io, csv, json, re
import numpy as np, pandas as pd

W = r'work'
R24 = os.path.join(W, 'atlas', 'out')
R24b = os.path.join(W, 'atlas_ext', 'out')
R30R = os.path.join(W, 'panel_three_species_parallel/out/R')
R29 = os.path.join(W, r'ipk_canola')
R26 = os.path.join(W, 'rice_bio/inputs')
R34 = os.path.join(W, 'locus_rice_canola_biology/out')
R27P = os.path.join(W, 'rice_transfer/out/prepared')
CHEN14 = 'data/cubic/external/step17/rice210_names/41588_2014_BFng3007_MOESM39_ESM.xlsx'
CHEN16 = os.path.join(R27P, 'grain_src/ncomms12767-s3_SupplementaryData2.csv')


def read_public(path, col='dataset'):
    """Read a CSV, dropping rows of the unpublished dataset before they are parsed into a table."""
    with open(path, encoding='utf-8') as f:
        header = f.readline()
        cols = next(csv.reader([header]))
        idx = cols.index(col) if col in cols else None
        keep = [header]
        for line in f:
            if idx is not None:
                v = next(csv.reader([line]))[idx]
                if 'UNPUB' in v.upper():
                    continue
            keep.append(line)
    return pd.read_csv(io.StringIO(''.join(keep)))


def key(name):
    if not isinstance(name, str) or not name.strip():
        return ''
    s = name.lower().strip()
    s = re.sub(r'^(hydrolysed|hydrolyzed|free)\s+', '', s)
    return re.sub(r'[^a-z0-9]', '', s)


# ---------------------------------------------------------------- class mapping (fixed before any rule fit)
PRIMARY = {
    'atlas': {'amino acids and derivatives', 'organic acids', 'sugars and sugar alcohols', 'fatty acids and lipids',
            'nucleotides and bases'},
    'rice_bio': {'amino_acid', 'organic_acid', 'sugar', 'nucleotide', 'lipid'},
    'ipk': {'amino_acid', 'organic_acid', 'carbohydrate'},
    'chen': {'amino acid', 'fatty acid', 'nucleic acid', 'nucleic acid derivative', 'saccharides', 'polyol',
             'organic acid', 'lysopc', 'phosphatidylcholine'},
    'gsl': set(),
}
SECONDARY = {
    'atlas': {'phenylpropanoids and other secondary metabolites'},
    'rice_bio': {'flavonoid', 'phenolic', 'terpene', 'amine'},
    'ipk': {'phenylpropanoid'},
    'chen': {'flavonoid', 'anthocyanin', 'polyphenol', 'ployphenol', 'phenylpropanoids', 'phenols', 'phenolamine',
             'terpene', 'terpenoid', 'alkaloid', 'carotene'},
    'gsl': {'glucosinolate'},
}


def class3(scheme, label):
    lab = str(label).strip().lower() if isinstance(label, str) else ''
    if lab in PRIMARY[scheme]:
        return 'primary'
    if lab in SECONDARY[scheme]:
        return 'secondary'
    return 'unannotated'


DESIGN = {  # how T relates to M (dataset level)
    'CUBIC_leaf': ('matched', 'same leaf sample for T and M'),
    'WiDiv': ('matched', 'same plant, same day, leaf (VT stage)'),
    'Rice210': ('matched', 'same tissue (flag leaf), T 2008 vs M 2009 season'),
    'IPK': ('matched', 'same pooled 14-DAS shoot powder for T and M'),
    'AMP_kernel': ('unmatched', '5-DAP kernel T vs mature kernel M'),
    'Canola_RIPR': ('T_only', 'G called from the same leaf RNA-seq reads; no valid G layer'),
    'CUBIC_kernel': ('no_T', ''), 'HZAU_leaf': ('no_T', ''), 'HZAU_grain': ('no_T', ''),
}
SPECIES = {'CUBIC_leaf': 'maize', 'CUBIC_kernel': 'maize', 'WiDiv': 'maize', 'AMP_kernel': 'maize',
           'Rice210': 'rice', 'HZAU_leaf': 'rice', 'HZAU_grain': 'rice', 'IPK': 'canola', 'Canola_RIPR': 'canola'}
PANEL = {'CUBIC_leaf': 'CUBIC multi-parent (24 founders) population', 'CUBIC_kernel': 'CUBIC multi-parent population',
         'WiDiv': 'diversity panel', 'AMP_kernel': 'association (diversity) panel', 'Rice210': 'RIL (ZS97 x MH63)',
         'HZAU_leaf': 'diversity panel (529)', 'HZAU_grain': 'diversity panel (529)',
         'IPK': 'breeding/diversity panel (477 parental lines)', 'Canola_RIPR': 'diversity panel (RIPR)'}

rows = []
cls_rows = []

# ---------------------------------------------------------------- atlas / atlas_ext atlas datasets
pred24 = read_public(os.path.join(R24, 'tables', 'predictability_all.csv'))
prop24 = read_public(os.path.join(R24, 'setup', 'properties_P1_P5.csv'))
inf24 = read_public(os.path.join(R24, 'tables', 'properties_infold.csv'))
pred24b = read_public(os.path.join(R24b, 'tables', 'predictability_all.csv'))
prop24b = read_public(os.path.join(R24b, 'tables', 'properties_all.csv'))
inf24b = read_public(os.path.join(R24b, 'tables', 'properties_infold.csv'))
rice_cls = pd.read_csv(os.path.join(R26, 'compound_classes.csv')).set_index('target')
rice_names = pd.read_csv(os.path.join(R26, 'compound_function_classes.csv')).set_index('target')

# locus alternative top-1 locus share (median over the same kind of 5 training folds; cross-check only)
alt = {}
base34 = os.path.join(R34, 'rice/intermediate')
for ds, fn in [('CUBIC_leaf', 'CUBIC_leaf_maize_summary.json'), ('Rice210', 'rice210_G_summary.json')]:
    s = pd.DataFrame(json.load(open(os.path.join(base34, fn), encoding='utf-8')))
    md = json.load(open(os.path.join(R24, 'setup', ds, 'metadata.json'), encoding='utf-8'))
    assert len(s) == len(md['targets'])
    alt[ds] = dict(zip(md['targets'], s['top1_share_median'].to_numpy(float)))  # position-mapped, atlas target order

for ds, P, Pr, I, src in [('CUBIC_leaf', pred24, prop24, inf24, 'atlas'), ('CUBIC_kernel', pred24, prop24, inf24, 'atlas'),
                         ('WiDiv', pred24, prop24, inf24, 'atlas'), ('Rice210', pred24, prop24, inf24, 'atlas'),
                         ('AMP_kernel', pred24b, prop24b, inf24b, 'atlas_ext'), ('Canola_RIPR', pred24b, prop24b, inf24b, 'atlas_ext')]:
    p = P[(P.dataset == ds) & (P.partition == 'random')].set_index('compound_id')
    pr = Pr[(Pr.dataset == ds)]
    if 'partition' in pr.columns:
        pr = pr[pr.partition == 'random']
    pr = pr.set_index('compound_id')
    inf = I[(I.dataset == ds) & (I.partition == 'random')].set_index('compound_id')
    assert p.index.is_unique and pr.index.is_unique and inf.index.is_unique
    assert set(p.index) == set(pr.index) == set(inf.index), ds
    tabdir = 'atlas' if src == 'atlas' else 'atlas_ext'
    for cid in p.index:
        r = p.loc[cid]; q = pr.loc[cid]
        name = str(r['compound'])
        if ds == 'Rice210':
            lab = rice_cls.loc[cid, 'coarse_class']; scheme = 'rice_bio'
            name = rice_names.loc[cid, 'name'] if cid in rice_names.index else name
            csrc = 'rice_bio/inputs/compound_classes.csv coarse_class (Gong 2013 S1 classes)'
        elif ds == 'Canola_RIPR':
            lab = 'glucosinolate'; scheme = 'gsl'; csrc = 'all 14 RIPR targets are glucosinolates (atlas_ext, panel_ext and pathway analyses)'
        else:
            lab = q['chemical_class']; scheme = 'atlas'; csrc = f'{tabdir} class_mapping (atlas_biology.classify)'
        c3 = class3(scheme, lab)
        valid_G = ds != 'Canola_RIPR'
        hasT = np.isfinite(r.get('R2_T', np.nan))
        rows.append(dict(
            dataset=ds, species=SPECIES[ds], panel=PANEL[ds], compound_id=cid, compound=name, compound_key=key(name),
            inchikey=q.get('inchikeys', np.nan) if ds not in ('Rice210', 'Canola_RIPR') else np.nan,
            N=int(r['n_observed']), Y_G=float(r['R2_G']),
            R2_T=float(r['R2_T']) if hasT else np.nan, R2_GT=float(r['R2_GT']) if hasT else np.nan,
            h2=float(q['h2_snp']), h2_at_grid_edge=bool(q['h2_at_grid_edge']), P7=float(inf.loc[cid, 'largest_locus_share']),
            s1_locus_alt_top1=alt.get(ds, {}).get(cid, np.nan),
            class_label=lab, class_scheme=scheme, class3=c3, has_valid_G=valid_G, T_design=DESIGN[ds][0],
            src_Y=f'{tabdir}/out/tables/predictability_all.csv (partition=random; R2_G/R2_T/R2_GT; n_observed)',
            src_h2=('atlas/out/setup/properties_P1_P5.csv h2_snp' if src == 'atlas' else 'atlas_ext/out/tables/properties_all.csv h2_snp (partition=random row)')
                   + ' [cv_core.REMLX on the dataset production K, all observed lines; h2_from_fit]',
            src_P7=f'{tabdir}/out/tables/properties_infold.csv largest_locus_share (partition=random; mean over 5 outer training folds of atlas_models.Genetics.largest_share)',
            src_class=csrc))

# ---------------------------------------------------------------- HZAU leaf / grain (classes from Chen 2014 / 2016)
hz = pd.read_csv(os.path.join(R30R, 'r30R_HZAU_P1_P7_R2G.csv'))
leafA = pd.read_excel(CHEN14, header=1)
leafA.columns = [str(c).strip() for c in leafA.columns]
leafA = leafA.set_index(leafA['Peak number'].astype(str).str.strip())
g2 = pd.read_csv(CHEN16)
g2.columns = [str(c).strip() for c in g2.columns]
g2 = g2.set_index(g2['Peak number'].astype(str).str.strip())
alt_hz = {}
for tis in ['leaf', 'grain']:
    s = pd.DataFrame(json.load(open(os.path.join(base34, f'{tis}_summary.json'), encoding='utf-8')))
    alt_hz[tis] = dict(zip(s.feature_id.astype(str), s.top1_share_median.astype(float)))
for _, r in hz.iterrows():
    tis = r['tissue']; ds = f'HZAU_{tis}'; fid = str(r['feature_id'])
    if tis == 'leaf':
        name = leafA.loc[fid, 'Compound'] if fid in leafA.index else np.nan
        lab = leafA.loc[fid, 'class'] if fid in leafA.index else np.nan
        csrc = 'Chen et al. 2014 Nat Genet Supplementary Table 3 (MOESM39) column class'
    else:
        name = g2.loc[fid, 'Compound name'] if fid in g2.index else np.nan
        lab = g2.loc[fid, 'Classes'] if fid in g2.index else np.nan
        csrc = 'Chen et al. 2016 Nat Commun Supplementary Data 2 column Classes'
    nm = name if isinstance(name, str) and name.strip() else fid
    rows.append(dict(
        dataset=ds, species='rice', panel=PANEL[ds], compound_id=fid, compound=nm, compound_key=key(name) if isinstance(name, str) else '',
        inchikey=np.nan, N=int(r['n_lines']), Y_G=float(r['R2_G']), R2_T=np.nan, R2_GT=np.nan,
        h2=float(r['P1_h2']), h2_at_grid_edge=np.nan, P7=float(r['P7_locus_share']),
        s1_locus_alt_top1=alt_hz[tis].get(fid, np.nan),
        class_label=lab, class_scheme='chen', class3=class3('chen', lab), has_valid_G=True, T_design='no_T',
        src_Y='panel_three_species_parallel/out/R/r30R_HZAU_P1_P7_R2G.csv R2_G (pooled outer random 5-fold, seed 20261130; REMLVec port of segment REMLX on segment grm)',
        src_h2='same file P1_h2 (atlas definition: REML on segment grm, all lines)',
        src_P7='same file P7_locus_share (in-fold EMMAX largest single-marker share; validated port of atlas Genetics.largest_share; mean over 5 folds)',
        src_class=csrc))

# ---------------------------------------------------------------- IPK canola (arms + properties)
ipk30 = pd.read_csv(os.path.join(R30R, 'r30R_IPK_P1_P7_R2G.csv')).set_index('target_id')
arms = pd.read_csv(os.path.join(R29, 'out/tables/per_target_arms_ipk.csv'))
arms = arms[arms.scheme == 'random'].set_index('compound')
i4 = pd.read_csv(os.path.join(R34, 'canola/tables/I4_IPK_concentration.csv')).set_index('target')
assert set(ipk30.index) == set(arms.index)
for cmp in ipk30.index:
    a = arms.loc[cmp]; q = ipk30.loc[cmp]
    assert abs(a['R2_G'] - q['R2_G']) < 1e-12
    lab = a['chemical_class'] if isinstance(a['chemical_class'], str) else np.nan
    rows.append(dict(
        dataset='IPK', species='canola', panel=PANEL['IPK'], compound_id=f"IPK{int(a['target_index']):03d}", compound=cmp,
        compound_key=key(cmp) if bool(a['is_named']) else '', inchikey=np.nan, N=np.nan,  # N filled from the lane job (missing cells per metabolite)
        Y_G=float(q['R2_G']), R2_T=float(a['R2_T']), R2_GT=float(a['R2_GT']),
        h2=float(q['P1_h2_atlas']), h2_at_grid_edge=np.nan, P7=float(q['P7_locus_share']),
        s1_locus_alt_top1=float(i4.loc[cmp, 'top1_locus_share']) if cmp in i4.index else np.nan,
        class_label=lab, class_scheme='ipk', class3=class3('ipk', lab), has_valid_G=True, T_design='matched',
        src_Y='ipk_canola/out/tables/per_target_arms_ipk.csv (scheme=random; R2_G/R2_T/R2_GT; ipk_lib reimplementation: VanRaden-1 GRM, REMLEigen GBLUP, ridge T, NNLS stack GT); R2_G equals the reference value exactly',
        src_h2='panel_three_species_parallel/out/R/r30R_IPK_P1_P7_R2G.csv P1_h2_atlas (atlas definition: REML on segment grm)',
        src_P7='same file P7_locus_share (in-fold EMMAX largest single-marker share, mean over 5 folds)',
        src_class='ipk_canola/ipk_metabolite_classes.csv (64 named; 90 Unknown MST unannotated)'))

T = pd.DataFrame(rows)
T['matched'] = T.T_design.map({'matched': 1, 'unmatched': 0})
T['primary'] = (T.class3 == 'primary').astype(int)
T['specialised_pathway'] = (T.class3 == 'secondary').astype(int)
T['Y_T'] = T['R2_GT'] - T['Y_G']
with np.errstate(divide='ignore', invalid='ignore'):
    ratio = T.P7 / T.h2
T['s1_raw_ratio'] = ratio
T['s1'] = np.clip(ratio, 0, 1)
T.loc[~np.isfinite(T.h2) | (T.h2 <= 0), 's1'] = np.nan
T['s1_clipped'] = (ratio > 1)
T['in_rule_A'] = T.has_valid_G & np.isfinite(T.Y_G) & np.isfinite(T.h2) & np.isfinite(T.s1)
T['in_rule_B'] = T.has_valid_G & T.T_design.isin(['matched', 'unmatched']) & np.isfinite(T.Y_T) & T.class3.isin(['primary', 'secondary'])
T.to_csv('expectation_training_table_base.csv', index=False)

# class mapping list
cm = (T.groupby(['dataset', 'class_scheme', T.class_label.fillna('(none / unnamed)'), 'class3']).size()
        .rename('n_metabolites').reset_index())
cm.to_csv('expectation_class_mapping.csv', index=False)
print(T.groupby('dataset').agg(n=('compound_id', 'size'), ruleA=('in_rule_A', 'sum'), ruleB=('in_rule_B', 'sum'),
                               primary=('primary', 'sum'), secondary=('specialised_pathway', 'sum'),
                               s1_clipped=('s1_clipped', 'sum')).to_string())
