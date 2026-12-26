"""R4 (enzyme-concentration rule) test in rice + cross-crop data properties.
2026-11-25. Reads only local annotation, locus and expression files listed below.
Outputs CSVs into ./r4_out/.
Sections:
  A  annotation: KEGG direct enzymes (main reactant pairs via RCLASS), own-pathway enzymes, enzyme families (MSU7 text)
  B  HZAU leaf/grain: proximity of the top in-fold GWAS locus (I2 loci) to enzyme genes; joint circular-shift
     null, locus-cluster collapse, other-compound label permutation; windows 100/200/300 kb; class split
  C  validated positive controls (HZAU; Rice210 cross-check)
  D  Rice210: T enzyme rank test (in-fold |r| percentile) and direct-enzyme ridge panel vs random probe sets;
     G (bins) proximity test
  E  rice flag-leaf panel (271): published QTL leads (Supplementary Table S8) proximity test
  F  LD decay (HZAU all / indica / japonica, CUBIC grid SNPs, Rice210 bins)
"""
import os, re, json, gzip, time
from math import comb
import numpy as np, pandas as pd
from scipy.stats import rankdata

OUT = "r4_out"; os.makedirs(OUT, exist_ok=True)
RD = "data/cubic/external/rice210_resources"; KD = os.path.join(RD, "kegg_r4")
WK = r"work"
R34 = os.path.join(WK, "locus_rice_canola_biology"); R26 = os.path.join(WK, "rice_bio")
GD = "data/cubic/external/r25_rice_search/geno529"
FD = "data/cubic/external/r36_downloads/rice_flagleaf_biorxiv2026_figshare"
B_PERM = 1000
GLOBAL = {"osa01100", "osa01110", "osa01120", "osa01200", "osa01210", "osa01212", "osa01230", "osa01232", "osa01240", "osa01250"}
AGLY = ["apigenin", "luteolin", "chrysoeriol", "tricin", "naringenin", "eriodictyol", "kaempferol", "quercetin", "isorhamnetin",
        "cyanidin", "peonidin", "delphinidin", "malvidin", "hesperetin", "diosmetin", "tricetin", "vitexin", "orientin"]
SPEC = ('flavonoid', 'anthocyanin', 'phenolamine', 'polyamine', 'polyphenol', 'ploypheno', 'alkaloid', 'phenylpropanoid')
SPEC_CLS = SPEC + ('terpen', 'phytohormone')
FAM = {'UGT': r'glucosyltransferase|glycosyltransferase|UDP-glucoronosyl|UDP-glucosyl', 'OMT': r'O-methyltransferase',
       'BAHD': r'transferase family protein|hydroxycinnamoyl|acyltransferase|benzoyltransferase', 'CYP': r'cytochrome P450',
       'DC': r'decarboxylase'}


def nrm(s):
    s = str(s).lower().replace("β", "beta").replace("α", "alpha").replace("γ", "gamma")
    return re.sub(r"[^a-z0-9]", "", s)


def rd(f):
    return pd.read_csv(os.path.join(KD, f), sep='\t', header=None, dtype=str)


# ---------------- A annotation ----------------
kc = pd.read_csv(os.path.join(RD, "kegg_list_compound.txt"), sep="\t", header=None, names=["cid", "names"], dtype=str)
syn = {}
for cid, ns in zip(kc.cid, kc.names):
    for n in str(ns).split(";"):
        k = nrm(n)
        if k:
            syn.setdefault(k, set()).add(cid.replace("cpd:", ""))


def match(nm, cls):
    t1, ag, t2 = set(), '', set()
    if nm and nm.lower() not in ('unknown', 'nan'):
        v = {nrm(nm)}
        v.add(nrm(nm[2:]) if nm[:2] in ("L-", "D-") else nrm("L-" + nm))
        if nm[:2] not in ("L-", "D-"):
            v.add(nrm("D-" + nm))
        for x in v:
            t1 |= syn.get(x, set())
        if not t1 and str(cls).lower().startswith(('flavon', 'anthocy')):
            low = nm.lower().replace('apeignin', 'apigenin')
            f = [a for a in AGLY if a in low]
            if f:
                ag = f[0]; t2 = syn.get(nrm(ag), set())
    return ';'.join(sorted(t1)), ag, ';'.join(sorted(t2))


coords = pd.read_csv(os.path.join(RD, "ensplants_osativa_gene_coords.tsv"), sep="\t", dtype=str)
coords.columns = ["rap", "chr", "start", "end", "strand"]
coords = coords[coords.rap.str.match(r"^Os\d{2}g\d{7}$") & coords.chr.isin([str(i) for i in range(1, 13)])].copy()
coords[['start', 'end']] = coords[['start', 'end']].astype(int); coords['chrom'] = 'chr' + coords.chr.str.zfill(2)
gi = pd.read_csv(os.path.join(RD, "Oryza_sativa.gene_info.gz"), sep="\t", dtype=str); gi = gi[gi["#tax_id"] == "39947"]
gi["rap"] = gi.LocusTag.fillna("").str.replace(r"^OSNPB_(\d{2})(\d{7})$", r"Os\1g\2", regex=True)
e2r = gi.loc[gi.rap.str.match(r"^Os\d{2}g\d{7}$"), ["GeneID", "rap"]].rename(columns={"GeneID": "entrez"})
ens = pd.read_csv(os.path.join(RD, "ensplants_osativa_gene_entrez.tsv"), sep="\t", dtype=str); ens.columns = ["rap", "entrez"]
e2r = pd.concat([e2r, ens.dropna()]).drop_duplicates(); e2r_d = e2r.groupby('entrez').rap.apply(set).to_dict()
rc = rd('link_reaction_compound.txt'); rc.columns = ['cid', 'rn']
rc['cid'] = rc.cid.str.replace('cpd:', ''); rc['rn'] = rc.rn.str.replace('rn:', '')
er = rd('link_enzyme_reaction.txt'); er.columns = ['rn', 'ec']; er['rn'] = er.rn.str.replace('rn:', '')
oe = rd('link_osa_enzyme.txt'); oe.columns = ['ec', 'gene']; oe['gene'] = oe.gene.str.replace('osa:', '')
rcl = rd('link_rclass_reaction.txt'); rcl.columns = ['rn', 'rc']
rcl['rn'] = rcl.rn.str.replace('rn:', ''); rcl['rc'] = rcl.rc.str.replace('rclass:', '').str.replace('rc:', '')
kr = rd('link_ko_reaction.txt'); kr.columns = ['rn', 'ko']; kr['rn'] = kr.rn.str.replace('rn:', '')
okk = rd('link_osa_ko.txt'); okk.columns = ['gene', 'ko']; okk['gene'] = okk.gene.str.replace('osa:', '')
rcp = json.load(open(os.path.join(KD, 'rclass_pairs.json')))
rn_cpds = rc.groupby('rn').cid.apply(set).to_dict(); rn_rcs = rcl.groupby('rn').rc.apply(list).to_dict()
rn2ec = er.groupby('rn').ec.apply(set).to_dict(); ec2g = oe.groupby('ec').gene.apply(set).to_dict()
rn2ko = kr.groupby('rn').ko.apply(set).to_dict(); ko2g = okk.groupby('ko').gene.apply(set).to_dict()
GENESET = set(coords.rap)
_direct_cache = {}


def direct_enzymes(cid):
    """rice genes (RAP) catalysing KEGG reactions in which cid is a main reactant (RCLASS pair with a partner in the reaction)."""
    if cid in _direct_cache:
        return _direct_cache[cid]
    rns = set()
    for rn in rc.loc[rc.cid == cid, 'rn']:
        cp = rn_cpds.get(rn, set())
        for r_ in rn_rcs.get(rn, []):
            if any((a == cid and b in cp) or (b == cid and a in cp) for a, b in rcp.get(r_, [])):
                rns.add(rn); break
    gs = set()
    for rn in rns:
        for ec in rn2ec.get(rn, ()):
            gs |= ec2g.get(ec, set())
        for ko in rn2ko.get(rn, ()):
            gs |= ko2g.get(ko, set())
    raps = set().union(*[e2r_d.get(g, set()) for g in gs]) & GENESET if gs else set()
    _direct_cache[cid] = raps
    return raps


lcp = pd.read_csv(os.path.join(RD, "kegg_link_compound_pathway.txt"), sep="\t", header=None, names=["path", "cid"], dtype=str)
lcp = lcp[lcp.path.str.startswith("path:map")].copy(); lcp["path"] = lcp.path.str.replace("path:map", "osa"); lcp["cid"] = lcp.cid.str.replace("cpd:", "")
osa_paths = set(pd.read_csv(os.path.join(RD, "kegg_list_pathway_osa.txt"), sep="\t", header=None, dtype=str)[0].str.replace("path:", ""))
lcp = lcp[lcp.path.isin(osa_paths) & ~lcp.path.isin(GLOBAL)]
lop = pd.read_csv(os.path.join(RD, "kegg_link_osa_pathway.txt"), sep="\t", header=None, names=["path", "gene"], dtype=str)
lop["path"] = lop.path.str.replace("path:", ""); lop["entrez"] = lop.gene.str.replace("osa:", "")
path_genes = lop.groupby("path").entrez.apply(set).to_dict(); cid_paths = lcp.groupby('cid').path.apply(set).to_dict()
ENZ = set().union(*[e2r_d.get(g, set()) for g in set(oe.gene)]) & GENESET


def kegg_sets(kegg_t1, kegg_t2):
    cids = [c for c in str(kegg_t1).split(';') if c and c != 'nan']; tier = 't1'
    if not cids:
        cids = [c for c in str(kegg_t2).split(';') if c and c != 'nan']; tier = 't2' if cids else ''
    D, P = set(), set()
    for c in cids:
        D |= direct_enzymes(c)
        for p in cid_paths.get(c, ()):
            P |= set().union(*[e2r_d.get(g, set()) for g in path_genes.get(p, set())])
    return tier, cids, D, P & ENZ


# MSU7 annotation onto RAP genes (max overlap, representative models), for enzyme families
msu = pd.read_csv(os.path.join(RD, "msu7_all.locus_brief_info.7.0"), sep="\t", dtype=str)
msu[['start', 'stop']] = msu[['start', 'stop']].astype(int)
ml = msu[msu.is_representative == 'Y'].groupby('locus').agg(chr=('chr', 'first'), start=('start', 'min'), end=('stop', 'max'),
                                                              ann=('annotation', 'first')).reset_index()
ml['chrom'] = 'chr' + ml.chr.str.replace('Chr', '').str.zfill(2)
r2m = {}
for c, g in ml.groupby('chrom'):
    gs = g.sort_values('start'); s = gs.start.values; e = gs.end.values; L_ = gs.locus.values
    for rap, st, en in coords.loc[coords.chrom == c, ['rap', 'start', 'end']].itertuples(index=False):
        i = np.searchsorted(s, en, side='right'); j = max(0, i - 30)
        ov = np.minimum(e[j:i], en) - np.maximum(s[j:i], st)
        if len(ov) and ov.max() > 0:
            r2m[rap] = L_[j:i][ov.argmax()]
coords['msu'] = coords.rap.map(r2m); coords['msu_ann'] = coords.msu.map(ml.set_index('locus').ann.to_dict())
ann = coords.msu_ann.fillna('')
famgenes = {k: set(coords.rap[ann.str.contains(v, case=False, regex=True)]) for k, v in FAM.items()}


def fams_for(name, cls):
    n = str(name).lower(); c = str(cls).lower(); f = set()
    if not n or not any(c.startswith(s) for s in SPEC):
        return f
    if re.search(r'glucoside|hexoside|pentoside|rutinoside|glycoside|rhamnoside|arabinoside|xyloside|galactoside|glucuronide|hexosyl|pentosyl|glucosyl', n): f.add('UGT')
    if re.search(r'methyl|methoxy|chrysoeriol|tricin|sakuranetin|isorhamnetin|peonidin|malvidin|syring|ferul|sinap|hesperetin|diosmetin', n): f.add('OMT')
    if re.search(r'malonyl|coumaroyl|feruloyl|caffeoyl|sinapoyl|cinnamoyl|benzoyl|acetyl|vanilloyl', n): f.add('BAHD')
    if c.startswith(('flavonoid', 'anthocyanin')): f.add('CYP')
    if c.startswith(('phenolamine', 'polyamine')) or re.search(r'putrescine|spermidine|agmatine|tyramine|tryptamine|serotonin', n): f.add('DC')
    return f


def fam_set(name, cls):
    f = fams_for(name, cls)
    return set().union(*[famgenes[x] for x in f]) if f else set()


CH = {}
for c, g in coords.groupby('chrom'):
    g = g.sort_values('start'); CH[c] = (g.start.values, g.end.values, g.rap.values)
MAXLEN = int((coords.end - coords.start).max())
snps = pd.read_csv(os.path.join(GD, 'geno529_snps.csv'))
CHRLEN = {c: max(int(coords[coords.chrom == c].end.max()), int(snps[snps.chrom == c].pos.max())) for c in CH}
CHROMS = sorted(CHRLEN)


def genes_near(chrom, pos, W):
    s, e, r = CH[chrom]; i0 = np.searchsorted(s, pos - W - MAXLEN); i1 = np.searchsorted(s, pos + W, side='right')
    return set(r[i0:i1][e[i0:i1] >= pos - W])


# ---------------- proximity test ----------------
def prep(fsub, lociT, setcol, use='top'):
    rows = []
    for _, r in fsub.iterrows():
        L = lociT[lociT.feature_id == r.feature_id].sort_values('lead_p')
        if use == 'top':
            L = L.head(1)
        if len(r[setcol]) > 0 and len(L) > 0:
            rows.append((r.feature_id, r[setcol], list(zip(L.chrom, L.lead_pos.astype(int)))))
    return rows


def clusters(rows, merge=250_000):
    pts = sorted([(ls[0][0], ls[0][1], i) for i, (_, _, ls) in enumerate(rows)])
    cl = np.zeros(len(rows), int); k = -1; last = (None, -1e12)
    for c, p, i in pts:
        if c != last[0] or p - last[1] > merge:
            k += 1
        cl[i] = k; last = (c, p)
    return cl


def proximity_test(fsub, lociT, setcol, W, B=B_PERM, seed=7, use='top', label=''):
    rng = np.random.default_rng(seed); rows = prep(fsub, lociT, setcol, use); n = len(rows)
    base = dict(label=label, set=setcol, W_kb=W // 1000, n_features=n)
    if n < 3:
        return base, None
    near = [set().union(*[genes_near(c, p, W) for c, p in ls]) for _, _, ls in rows]; sets = [s for _, s, _ in rows]
    obs = np.array([len(a & b) > 0 for a, b in zip(near, sets)]); o = obs.mean()
    cl = clusters(rows); ncl = cl.max() + 1
    ocl = np.mean([obs[cl == k].any() for k in range(ncl)])
    jc = np.empty(B); jcl = np.empty(B)
    for b in range(B):
        off = {c: int(rng.integers(1, CHRLEN[c])) for c in CHROMS}
        hh = np.array([len(set().union(*[genes_near(c, (p + off[c]) % CHRLEN[c], W) for c, p in ls]) & s) > 0 for _, s, ls in rows])
        jc[b] = hh.mean(); jcl[b] = np.mean([hh[cl == k].any() for k in range(ncl)])
    csets = [set().union(*[sets[i] for i in np.where(cl == k)[0]]) for k in range(ncl)]
    cnear = [set().union(*[near[i] for i in np.where(cl == k)[0]]) for k in range(ncl)]
    permcl = np.empty(B)
    for b in range(B):
        pi = rng.permutation(ncl); permcl[b] = np.mean([len(cnear[i] & csets[pi[i]]) > 0 for i in range(ncl)])
    base.update(n_hit=int(obs.sum()), obs_hit=o, null_jointshift_mean=jc.mean(), p_jointshift=(1 + (jc >= o).sum()) / (B + 1),
                n_clusters=int(ncl), n_cluster_hit=int(round(ocl * ncl)), obs_cluster_hit=ocl,
                null_cluster_shift_mean=jcl.mean(), null_cluster_shift_q025=np.quantile(jcl, .025),
                null_cluster_shift_q975=np.quantile(jcl, .975), p_cluster_shift=(1 + (jcl >= ocl).sum()) / (B + 1),
                null_cluster_othercompound_mean=permcl.mean(), null_cluster_othercompound_q975=np.quantile(permcl, .975),
                p_cluster_othercompound=(1 + (permcl >= ocl).sum()) / (B + 1),
                hit_features=';'.join(f for (f, _, _), h in zip(rows, obs) if h))
    detail = [(f, ls[0][0], ls[0][1], ';'.join(sorted(nr & s))) for (f, s, ls), nr, h in zip(rows, near, obs) if h]
    return base, detail


if __name__ == "__main__":
    t0 = time.time()
    # ---------------- B HZAU ----------------
    L3 = pd.read_excel("data/cubic/external/step8/rice_leaf_Chen2014/ng3007_SuppTable3_MRM_transitions_names.xlsx", header=1)
    L3 = L3.rename(columns={'Peak number': 'feature_id', 'Compound': 'name', 'class': 'class'})
    G2 = pd.read_excel("data/cubic/external/step8/rice_grain_Chen2016/ncomms12767_SuppData2_MRM_transitions.xlsx", header=1)
    G2 = G2.rename(columns={'Peak number': 'feature_id', 'Compound name': 'name', 'Classes': 'class'})
    hz = []
    for t, d in [('leaf', L3), ('grain', G2)]:
        d = d[d.feature_id.astype(str).str.startswith('mr')].copy()
        d['name'] = d['name'].astype(str).str.strip().replace({'nan': ''}); d['tissue'] = t
        hz.append(d[['tissue', 'feature_id', 'name', 'class']])
    hz = pd.concat(hz, ignore_index=True)
    loci = pd.read_csv(os.path.join(R34, 'out/rice/tables/I2_HZAU_all_loci.csv'))
    hasloc = set(zip(loci.tissue, loci.feature_id))
    recs = []
    for _, r in hz.iterrows():
        k1, ag, k2 = match(r['name'], r['class'])
        tier, cids, D, P = kegg_sets(k1, k2)
        recs.append(dict(tissue=r.tissue, feature_id=r.feature_id, name=r['name'], cls=r['class'], tier=tier, cids=';'.join(cids),
                         D=D, P=P, F=fam_set(r['name'], r['class']), has_locus=(r.tissue, r.feature_id) in hasloc))
    fs = pd.DataFrame(recs); fs['named'] = fs['name'].ne('') & fs['name'].str.lower().ne('unknown')
    fs['spec'] = fs.cls.astype(str).str.lower().str.startswith(SPEC_CLS)
    for c in 'DPF':
        fs['n' + c] = fs[c].apply(len)
    fs.drop(columns=['D', 'P', 'F']).to_csv(os.path.join(OUT, 'R4_HZAU_feature_annotation.csv'), index=False)
    res, det = [], []
    for t in ['leaf', 'grain']:
        lt = loci[loci.tissue == t]
        for tiers, tl in [(['t1'], 'KEGG exact'), (['t1', 't2'], 'KEGG exact+aglycone')]:
            sub = fs[(fs.tissue == t) & fs.tier.isin(tiers) & fs.has_locus]
            for sc in ['D', 'P']:
                for W in [100_000, 200_000, 300_000]:
                    b, dd = proximity_test(sub, lt, sc, W, label=f'HZAU {t} | {tl}'); res.append(b)
                    if dd and W == 200_000:
                        det += [(t, tl, sc) + x for x in dd]
        subF = fs[(fs.tissue == t) & (fs.nF > 0) & fs.has_locus]
        for W in [100_000, 200_000, 300_000]:
            b, dd = proximity_test(subF, lt, 'F', W, label=f'HZAU {t} | enzyme family (specialised)'); res.append(b)
            if dd and W == 200_000:
                det += [(t, 'family', 'F') + x for x in dd]
    # class split, both tissues pooled
    lb = loci.assign(feature_id=loci.tissue + ':' + loci.feature_id)
    for grp, flag in [('specialised', True), ('primary', False)]:
        sub = fs[fs.tier.isin(['t1', 't2']) & fs.has_locus & (fs.spec == flag)].copy(); sub['feature_id'] = sub.tissue + ':' + sub.feature_id
        for sc in ['D', 'P']:
            res.append(proximity_test(sub, lb, sc, 200_000, label=f'HZAU leaf+grain | {grp} (KEGG exact+aglycone)')[0])
    pd.DataFrame(res).to_csv(os.path.join(OUT, 'R4_HZAU_proximity_tests.csv'), index=False)
    dt = pd.DataFrame(det, columns=['tissue', 'set_source', 'set', 'feature_id', 'chrom', 'lead_pos', 'enzyme_genes_within_200kb'])
    nm = fs.set_index(['tissue', 'feature_id'])
    dt['name'] = [nm.loc[(a, b), 'name'] for a, b in zip(dt.tissue, dt.feature_id)]
    annd = coords.set_index('rap')
    dt['gene_annotation'] = [' | '.join(f"{g} {annd.msu.get(g, '')}: {str(annd.msu_ann.get(g, ''))[:60]}" for g in s.split(';')) for s in dt.enzyme_genes_within_200kb]
    dt.to_csv(os.path.join(OUT, 'R4_HZAU_hits_detail.csv'), index=False)
    print('B done', round(time.time() - t0))

    # ---------------- C positive controls ----------------
    pc = pd.read_csv(os.path.join(R34, 'out/rice/tables/I2_positive_control_recovery.csv'))
    val = {'Os07g32060': 'flavone 5-O-glucosyltransferase (OsUGT707A2)', 'Os02g57760': 'nicotinate N-methyltransferase',
           'Os12g27220': 'spermidine hydroxycinnamoyltransferase OsSHT1', 'Os09g37200': 'putrescine hydroxycinnamoyltransferase OsPHT',
           'Os04g56910': 'agmatine hydroxycinnamoyltransferase OsAHT2', 'Os12g13800': 'naringenin 7-O-methyltransferase OsNOMT',
           'Os01g53460': 'flavone 7-O-glucosyltransferase (OsUGT706D1)'}
    pcv = pc[pc.gene.isin(val)].copy(); pcv['enzyme'] = pcv.gene.map(val)
    # distance from each locus lead SNP to the MSU7 gene body (same assembly as RiceVarMap SNPs)
    mlx = ml.set_index('locus')
    pcv['msu7_start'] = [int(mlx.loc['LOC_' + g, 'start']) for g in pcv.gene]
    pcv['msu7_end'] = [int(mlx.loc['LOC_' + g, 'end']) for g in pcv.gene]
    rr = []
    for _, row in pcv.iterrows():
        L = loci[(loci.tissue == row.tissue) & (loci.feature_id == row.trait)].sort_values('lead_p').reset_index(drop=True)
        if L.empty:
            rr.append((np.nan, np.nan, np.nan)); continue
        gap = np.maximum(0, np.maximum(row.msu7_start - L.lead_pos, L.lead_pos - row.msu7_end))
        d_ = np.where(L.chrom == row.chrom, gap, np.inf)
        rr.append((d_.min(), int(d_.argmin()) + 1, L.lead_share.iloc[int(d_.argmin())]))
    pcv[['nearest_locus_dist_bp', 'rank_of_nearest_locus', 'share_of_nearest_locus']] = rr
    pcv['recovered_100kb'] = pcv.nearest_locus_dist_bp <= 100_000; pcv['recovered_200kb'] = pcv.nearest_locus_dist_bp <= 200_000
    pcv.to_csv(os.path.join(OUT, 'R4_rice_validated_positive_controls_HZAU.csv'), index=False)

    # ---------------- D Rice210 ----------------
    ckm = pd.read_csv(os.path.join(R26, 'inputs/compound_kegg_map.csv')); pgm = pd.read_csv(os.path.join(R26, 'inputs/probe_gene_map.csv'))
    S = os.path.join(R26, 'out/setup/Rice210'); md = json.load(open(os.path.join(S, 'metadata.json'), encoding='utf-8'))
    XT = np.load(os.path.join(S, 'X.npy')); YR = np.load(os.path.join(S, 'Y.npy')); folds = json.load(open(os.path.join(S, 'design.json')))['partitions']['random']
    pidx = {p: i for i, p in enumerate(md['gene_names'])}; rap2probe = {}
    for p, r_ in zip(pgm.probe, pgm.rap):
        if isinstance(r_, str):
            rap2probe.setdefault(r_, set()).add(pidx[p])
    to_pr = lambda raps: sorted(set().union(*[rap2probe.get(r, set()) for r in raps])) if raps else []
    rf = []
    for j, r in ckm.iterrows():
        tier, cids, D, P = kegg_sets(r.kegg_cids_tier1, r.kegg_cids_tier2)
        nmm = r['name'] if isinstance(r['name'], str) else ''
        F = fam_set(nmm, r.S1_class)
        rf.append(dict(j=j, feature_id=r.target, name=nmm, cls=r.S1_class, tier=tier, D=D, P=P, F=F, Dp=to_pr(D), Pp=to_pr(P), Fp=to_pr(F)))
    rf = pd.DataFrame(rf)

    def zs(A):
        A = A - A.mean(0); s = A.std(0); s[s == 0] = 1; return A / s
    absr = np.zeros((XT.shape[1], YR.shape[1]))
    for f in folds:
        tr = np.array(f['train']); absr += np.abs(zs(XT[tr].astype(float)).T @ zs(YR[tr].astype(float)) / len(tr))
    absr /= len(folds)
    pct = np.apply_along_axis(lambda v: (rankdata(v) - 0.5) / len(v), 0, absr)

    def rank_test(df, sc, label, seed=11, B=2000):
        rng = np.random.default_rng(seed); d = df[df[sc].apply(len) > 0]; js = d.j.values; sets = list(d[sc]); n = len(d)
        of = np.array([pct[s, j].mean() for s, j in zip(sets, js)]); o = np.median(of)
        perm = np.array([np.median([pct[sets[i], js[k]].mean() for k, i in enumerate(rng.permutation(n))]) for _ in range(B)])
        rnd = np.array([np.median([pct[rng.choice(pct.shape[0], len(s), replace=False), j].mean() for s, j in zip(sets, js)]) for _ in range(B)])
        g = pd.Series(of).groupby(pd.Series([str(tuple(s)) for s in sets]).values).mean()
        return dict(label=label, set=sc[0], n_features=n, n_unique_sets=len(g), median_percentile_obs=o, null_othercompound_median=np.median(perm),
                    p_othercompound=(1 + (perm >= o).sum()) / (B + 1), null_randomprobes_median=np.median(rnd), p_randomprobes=(1 + (rnd >= o).sum()) / (B + 1),
                    median_percentile_unique_sets=g.median())
    rt = []
    for tiers, tl in [(['t1'], 'KEGG exact'), (['t1', 't2'], 'KEGG exact+aglycone')]:
        for sc in ['Dp', 'Pp']:
            rt.append(rank_test(rf[rf.tier.isin(tiers)], sc, f'Rice210 T | {tl}'))
    rt.append(rank_test(rf, 'Fp', 'Rice210 T | enzyme family (specialised)'))
    lams = np.logspace(-3, 3, 13)

    def ridge_pred(Xtr, ytr, Xte):
        mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1; A = (Xtr - mu) / sd; Bm = (Xte - mu) / sd; ym = ytr.mean(); yc = ytr - ym
        U, s, Vt = np.linalg.svd(A, full_matrices=False); n = len(ytr); Uy = U.T @ yc; best = None
        for lf in lams:
            lam = lf * n; d = s ** 2 / (s ** 2 + lam); g = np.mean((yc - U @ (d * Uy)) ** 2) / (1 - d.sum() / n) ** 2
            if best is None or g < best[0]:
                best = (g, lam)
        return Bm @ (Vt.T @ ((s / (s ** 2 + best[1])) * Uy)) + ym

    def cv_r(cols, j):
        pred = np.zeros(len(YR))
        for f in folds:
            tr = np.array(f['train']); te = np.array(f['test'])
            pred[te] = ridge_pred(XT[np.ix_(tr, cols)].astype(float), YR[tr, j], XT[np.ix_(te, cols)].astype(float))
        return 0.0 if np.std(pred) == 0 else np.corrcoef(pred, YR[:, j])[0, 1]
    rng = np.random.default_rng(5); NR = 100; prow = []
    d = rf[(rf.tier != '') & (rf.Dp.apply(len) >= 3)]
    for _, r in d.iterrows():
        k = len(r.Dp); ro = cv_r(r.Dp, r.j); rrnd = np.array([cv_r(np.sort(rng.choice(XT.shape[1], k, replace=False)), r.j) for _ in range(NR)])
        prow.append(dict(feature_id=r.feature_id, name=r['name'], cls=r.cls, tier=r.tier, n_probes=k, r_direct=ro, r_random_median=np.median(rrnd),
                         pct_vs_random=(rrnd < ro).mean(), setkey=str(tuple(r.Dp)), **{f'rand{i}': v for i, v in enumerate(rrnd)}))
    pr = pd.DataFrame(prow); pr['delta_r'] = pr.r_direct - pr.r_random_median
    RR = pr[[f'rand{i}' for i in range(NR)]].values - pr.r_random_median.values[:, None]
    o_f = pr.delta_r.median(); null_f = np.median(RR, 0)
    o_s = pr.groupby('setkey').delta_r.median().median(); null_s = np.array([pd.Series(RR[:, b]).groupby(pr.setkey.values).median().median() for b in range(NR)])
    rt.append(dict(label='Rice210 T | direct-enzyme ridge panel vs random probes (feature level)', set='D', n_features=len(pr), n_unique_sets=pr.setkey.nunique(),
                   median_delta_r=o_f, null_q975=np.quantile(null_f, .975), p_randomprobes=(1 + (null_f >= o_f).sum()) / (NR + 1), frac_above_own_q95=(pr.pct_vs_random >= .95).mean()))
    rt.append(dict(label='Rice210 T | direct-enzyme ridge panel vs random probes (unique-set level)', set='D', n_features=len(pr), n_unique_sets=pr.setkey.nunique(),
                   median_delta_r=o_s, null_q975=np.quantile(null_s, .975), p_randomprobes=(1 + (null_s >= o_s).sum()) / (NR + 1)))
    pd.DataFrame(rt).to_csv(os.path.join(OUT, 'R4_Rice210_T_enzyme_tests.csv'), index=False)
    pr.drop(columns=[f'rand{i}' for i in range(NR)]).to_csv(os.path.join(OUT, 'R4_Rice210_T_direct_enzyme_ridge_per_feature.csv'), index=False)
    print('D-T done', round(time.time() - t0))
    r3 = pd.read_csv(os.path.join(R34, 'out/rice/tables/I3_Rice210_all_loci.csv')).rename(columns={'mcode': 'feature_id'})
    rf['has_locus'] = rf.feature_id.isin(set(r3.feature_id))
    # validated HZAU enzymes: are the same compounds measured in Rice210, and do they have a locus near the gene?
    keys = {'sakuranetin': 'Os12g13800', 'feruloylputrescine': 'Os09g37200', 'coumaroylspermidine': 'Os12g27220',
            'apigenin5oglucoside': 'Os07g32060', 'trigonelline': 'Os02g57760', 'feruloylagmatine': 'Os04g56910', 'apigenin7oglucoside': 'Os01g53460'}
    nn = ckm['name'].fillna('').map(nrm); vr = []
    for k, g in keys.items():
        hitf = ckm[nn.str.contains(k)]; gl = mlx.loc['LOC_' + g]
        if hitf.empty:
            vr.append(dict(compound_key=k, gene=g, rice210_feature='not measured')); continue
        for _, r in hitf.iterrows():
            L = r3[r3.feature_id == r.target]; same = L[L.chrom == gl.chrom]
            gap = np.maximum(0, np.maximum(gl.start - same.lead_pos, same.lead_pos - gl.end)) if len(same) else pd.Series(dtype=float)
            vr.append(dict(compound_key=k, gene=g, rice210_feature=r.target, rice210_name=r['name'], n_loci=len(L),
                           nearest_locus_same_chr_Mb=(gap.min() / 1e6 if len(gap) else np.nan)))
    pd.DataFrame(vr).to_csv(os.path.join(OUT, 'R4_rice_validated_positive_controls_Rice210.csv'), index=False)
    gres = []
    for W in [200_000, 1_000_000, 2_300_000]:
        for sc in ['D', 'P']:
            gres.append(proximity_test(rf[(rf.tier != '') & rf.has_locus], r3, sc, W, label='Rice210 G bins | KEGG exact+aglycone')[0])
        gres.append(proximity_test(rf[(rf.F.apply(len) > 0) & rf.has_locus], r3, 'F', W, label='Rice210 G bins | enzyme family (specialised)')[0])

    # ---------------- E flag-leaf panel (published QTL) ----------------
    s1 = pd.read_excel(os.path.join(FD, 'biorxiv_SI', 'media-1.xlsx'), sheet_name='Supplementary Table S1', header=3)
    s8 = pd.read_excel(os.path.join(FD, 'biorxiv_SI', 'media-1.xlsx'), sheet_name='Supplementary Table S8', header=3)
    s8 = s8.rename(columns={'msSNP                  (Marker)': 'mssnp'}); s8 = s8[s8.Name.notna() & s8.Chr.notna()].copy()
    s8['lead_pos'] = s8.mssnp.astype(str).str.extract(r'Chr\d+pos(\d+)')[0].astype(float).astype(int)
    s8['lead_p'] = -pd.to_numeric(s8.LOD.astype(str).str.split().str[0], errors='coerce')
    s8['chrom'] = 'chr' + s8.Chr.astype(int).astype(str).str.zfill(2); s8['feature_id'] = s8.Name.str.strip()
    ff = []
    for _, r in s1.iterrows():
        k1, ag, k2 = match(str(r.Name).strip(), r['Metabolite class'])
        tier, cids, D, P = kegg_sets(k1, k2)
        ff.append(dict(feature_id=str(r.Name).strip(), cls=r['Metabolite class'], tier=tier, D=D, P=P))
    ff = pd.DataFrame(ff); ff['has_locus'] = ff.feature_id.isin(set(s8.feature_id))
    for W in [100_000, 200_000, 300_000]:
        for sc in ['D', 'P']:
            gres.append(proximity_test(ff[(ff.tier != '') & ff.has_locus], s8, sc, W, label='Flag-leaf 271 | published QTL leads, KEGG exact')[0])
    pd.DataFrame(gres).to_csv(os.path.join(OUT, 'R4_Rice210G_flagleaf_proximity_tests.csv'), index=False)
    print('done', round(time.time() - t0))
