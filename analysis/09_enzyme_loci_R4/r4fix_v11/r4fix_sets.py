# Release v1.1: inputs are read from the folder given by the environment variable R4_INPUT (default: the working folder);
# see analysis/09_enzyme_loci_R4/README_r4fix_v11.md for the list of input files.
# R4 fix: rebuild the Rice210 compound -> KEGG (tier1 exact, tier2 aglycone) mapping with the release match() rule, and the
# direct-enzyme (D), own-pathway (P) and enzyme-family (F) rice gene sets, from KEGG REST (downloaded 2026-12-08), Ensembl Plants
# r62 GFF3 gene coordinates (IRGSP-1.0), NCBI gene_info and MSU7 locus_brief_info. Writes r210_sets.pkl and r210_feature_annotation.csv.
import pandas as pd, numpy as np, gzip, re, json, os, time, subprocess
K = os.path.join(os.environ.get('R4_INPUT', '.'), 'kegg', '')
LIB = os.path.join(os.environ.get('R4_INPUT', '.'), '')
def rd(f, cols): return pd.read_csv(K + f, sep='\t', header=None, names=cols, dtype=str)
def nrm(s):
    s = str(s).lower().replace("β", "beta").replace("α", "alpha").replace("γ", "gamma"); return re.sub(r"[^a-z0-9]", "", s)
AGLY = ["apigenin", "luteolin", "chrysoeriol", "tricin", "naringenin", "eriodictyol", "kaempferol", "quercetin", "isorhamnetin",
        "cyanidin", "peonidin", "delphinidin", "malvidin", "hesperetin", "diosmetin", "tricetin", "vitexin", "orientin"]
kc = pd.read_csv(os.path.join(os.environ.get('R4_INPUT', '.'), 'kegg_list_compound.txt'), sep='\t', header=None, names=['cid', 'names'], dtype=str)
syn = {}
for cid, ns in zip(kc.cid, kc.names):
    for n in str(ns).split(';'):
        k = nrm(n)
        if k: syn.setdefault(k, set()).add(cid.replace('cpd:', ''))
def match(nm, cls):
    t1, ag, t2 = set(), '', set()
    if nm and str(nm).lower() not in ('unknown', 'nan'):
        nm = str(nm); v = {nrm(nm)}
        v.add(nrm(nm[2:]) if nm[:2] in ("L-", "D-") else nrm("L-" + nm))
        if nm[:2] not in ("L-", "D-"): v.add(nrm("D-" + nm))
        for x in v: t1 |= syn.get(x, set())
        if not t1 and str(cls).lower().startswith(('flavon', 'anthocy')):
            low = nm.lower().replace('apeignin', 'apigenin'); f = [a for a in AGLY if a in low]
            if f: ag = f[0]; t2 = syn.get(nrm(ag), set())
    return sorted(t1), ag, sorted(t2)
N = pd.read_csv(LIB + 'rice210_names_with_Gong2013_S1_20261112.csv')
N['mcode'] = ['M%05d' % (i + 1) for i in range(len(N))]
rows = []
for r in N.itertuples():
    t1, ag, t2 = match(r.final_name, r.S1_class)
    tier = 't1' if t1 else ('t2' if t2 else ''); cids = t1 if t1 else t2
    rows.append(dict(mcode=r.mcode, feature_id=r.feature_id, name=r.final_name, cls=r.S1_class, tier=tier, aglycone=ag, cids=';'.join(cids)))
A = pd.DataFrame(rows)
# gene coordinates (IRGSP-1.0, Ensembl Plants) and Entrez -> RAP
co = []
for l in gzip.open(K + 'osa.gff3.gz', 'rt'):
    if l.startswith('#'): continue
    p = l.split('\t')
    if len(p) > 8 and p[2] in ('gene', 'ncRNA_gene', 'pseudogene'):
        m = re.search(r'ID=gene:(Os\d{2}g\d{7})', p[8])
        if m and p[0] in [str(i) for i in range(1, 13)]: co.append((m.group(1), 'chr' + p[0].zfill(2), int(p[3]), int(p[4])))
co = pd.DataFrame(co, columns=['rap', 'chrom', 'start', 'end']).drop_duplicates('rap')
gi = pd.read_csv(K + 'gene_info.gz', sep='\t', dtype=str); gi = gi[gi['#tax_id'] == '39947']
gi['rap'] = gi.LocusTag.fillna('').str.replace(r'^OSNPB_(\d{2})(\d{7})$', r'Os\1g\2', regex=True)
e2r = gi[gi.rap.isin(set(co.rap))].groupby('GeneID').rap.apply(set).to_dict()
rc = rd('link_reaction_compound.txt', ['cid', 'rn']); rc.cid = rc.cid.str[4:]; rc.rn = rc.rn.str[3:]
er = rd('link_enzyme_reaction.txt', ['rn', 'ec']); er.rn = er.rn.str[3:]
oe = rd('link_osa_enzyme.txt', ['ec', 'g']); oe.g = oe.g.str[4:]
rcl = rd('link_rclass_reaction.txt', ['rn', 'rc']); rcl.rn = rcl.rn.str[3:]; rcl.rc = rcl.rc.str.replace('rc:', '')
kr = rd('link_ko_reaction.txt', ['rn', 'ko']); kr.rn = kr.rn.str[3:]
ok = rd('link_osa_ko.txt', ['g', 'ko']); ok.g = ok.g.str[4:]
pc = rd('link_pathway_compound.txt', ['cid', 'path']); pc = pc[pc.path.str.startswith('path:map')]; pc.cid = pc.cid.str[4:]; pc['path'] = 'osa' + pc.path.str[8:]
osa = set(rd('list_pathway_osa.txt', ['p', 'n']).p.str.replace('path:', ''))
GLOBAL = {"osa01100", "osa01110", "osa01120", "osa01200", "osa01210", "osa01212", "osa01230", "osa01232", "osa01240", "osa01250"}
pc = pc[pc.path.isin(osa) & ~pc.path.isin(GLOBAL)]
op = rd('link_osa_pathway.txt', ['path', 'g']); op.g = op.g.str[4:]; op.path = op.path.str.replace('path:', '')
cids = sorted({c for s in A.cids for c in s.split(';') if c})
rn_c = rc.groupby('rn').cid.apply(set).to_dict(); c_rn = rc[rc.cid.isin(cids)].groupby('cid').rn.apply(set).to_dict()
rn_rc = rcl.groupby('rn').rc.apply(set).to_dict()
need = sorted({r for c in cids for rn in c_rn.get(c, ()) for r in rn_rc.get(rn, ())})
RP = json.load(open('rclass_pairs.json'))
todo = [x for x in need if x not in RP]; print('cids', len(cids), 'rclass needed', len(need), 'to fetch', len(todo), flush=True)
for i in range(0, len(todo), 10):
    txt = subprocess.run(['curl', '-s', '-m', '60', 'https://rest.kegg.jp/get/' + '+'.join('rc:' + x for x in todo[i:i + 10])], capture_output=True, text=True).stdout
    for ent in txt.split('///'):
        m = re.search(r'ENTRY\s+(RC\d+)', ent)
        if not m: continue
        mm = re.search(r'RPAIR\s+(.*?)\n[A-Z]', ent, re.S)
        RP[m.group(1)] = re.findall(r'(C\d{5})_(C\d{5})', mm.group(1)) if mm else []
    json.dump(RP, open('rclass_pairs.json', 'w')); time.sleep(0.35)
miss = [x for x in need if x not in RP]
if miss: raise SystemExit('rclass incomplete: %d missing' % len(miss))
rn2ec = er.groupby('rn').ec.apply(set).to_dict(); ec2g = oe.groupby('ec').g.apply(set).to_dict()
rn2ko = kr.groupby('rn').ko.apply(set).to_dict(); ko2g = ok.groupby('ko').g.apply(set).to_dict()
def torap(gs): return set().union(*[e2r.get(g, set()) for g in gs]) if gs else set()
def direct(c):
    rns = set()
    for rn in c_rn.get(c, ()):
        cp = rn_c[rn]
        if any((a == c and b in cp) or (b == c and a in cp) for r in rn_rc.get(rn, ()) for a, b in RP.get(r, [])): rns.add(rn)
    gs = set()
    for rn in rns:
        for ec in rn2ec.get(rn, ()): gs |= ec2g.get(ec, set())
        for ko in rn2ko.get(rn, ()): gs |= ko2g.get(ko, set())
    return torap(gs)
ENZ = torap(set(oe.g)); c_p = pc.groupby('cid').path.apply(set).to_dict(); p_g = op.groupby('path').g.apply(set).to_dict()
def pathset(c): return set().union(*[torap(p_g.get(p, set())) for p in c_p.get(c, ())]) & ENZ if c in c_p else set()
msu = pd.read_csv(os.path.join(os.environ.get('R4_INPUT', '.'), 'msu_7.0.txt'), sep='\t', dtype=str); msu = msu[msu['chr'].str.match(r'^Chr\d+$')]
msu[['start', 'stop']] = msu[['start', 'stop']].astype(int)
ml = msu[msu.is_representative == 'Y'].groupby('locus').agg(chr=('chr', 'first'), start=('start', 'min'), end=('stop', 'max'), ann=('annotation', 'first')).reset_index()
ml['chrom'] = 'chr' + ml.chr.str.replace('Chr', '').str.zfill(2)
r2ann, r2msu = {}, {}
for c, g in co.groupby('chrom'):
    m = ml[ml.chrom == c]; ms, me, ma, mloc = m.start.values, m.end.values, m.ann.values, m.locus.values
    for rap, s, e in zip(g.rap, g.start, g.end):
        ov = np.minimum(me, e) - np.maximum(ms, s)
        if len(ov) and ov.max() > 0: r2ann[rap] = ma[ov.argmax()]; r2msu[rap] = mloc[ov.argmax()]
FAM = {'UGT': r'glucosyltransferase|glycosyltransferase|UDP-glucoronosyl|UDP-glucosyl', 'OMT': r'O-methyltransferase',
       'BAHD': r'transferase family protein|hydroxycinnamoyl|acyltransferase|benzoyltransferase', 'CYP': r'cytochrome P450', 'DC': r'decarboxylase'}
ann = pd.Series(r2ann); famg = {k: set(ann.index[ann.str.contains(v, case=False, regex=True)]) for k, v in FAM.items()}
SPEC = ('flavonoid', 'anthocyanin', 'phenolamine', 'polyamine', 'polyphenol', 'ploypheno', 'alkaloid', 'phenylpropanoid')
def fams(n, c):
    n = str(n).lower(); c = str(c).lower(); f = set()
    if n in ('', 'nan') or not c.startswith(SPEC): return f
    if re.search(r'glucoside|hexoside|pentoside|rutinoside|glycoside|rhamnoside|arabinoside|xyloside|galactoside|glucuronide|hexosyl|pentosyl|glucosyl', n): f.add('UGT')
    if re.search(r'methyl|methoxy|chrysoeriol|tricin|sakuranetin|isorhamnetin|peonidin|malvidin|syring|ferul|sinap|hesperetin|diosmetin', n): f.add('OMT')
    if re.search(r'malonyl|coumaroyl|feruloyl|caffeoyl|sinapoyl|cinnamoyl|benzoyl|acetyl|vanilloyl', n): f.add('BAHD')
    if c.startswith(('flavonoid', 'anthocyanin')): f.add('CYP')
    if c.startswith(('phenolamine', 'polyamine')) or re.search(r'putrescine|spermidine|agmatine|tyramine|tryptamine|serotonin', n): f.add('DC')
    return f
D_, P_, F_ = [], [], []
for r in A.itertuples():
    cs = [c for c in r.cids.split(';') if c]
    D_.append(set().union(*[direct(c) for c in cs]) if cs else set()); P_.append(set().union(*[pathset(c) for c in cs]) if cs else set())
    fs = fams(r.name, r.cls); F_.append(set().union(*[famg[x] for x in fs]) if fs else set())
A['D'], A['P'], A['F'] = D_, P_, F_
for c in 'DPF': A['n' + c] = A[c].apply(len)
A.to_pickle('r210_sets.pkl'); co.assign(msu=co.rap.map(r2msu), msu_ann=co.rap.map(r2ann)).to_csv('rice_gene_coords_irgsp1.csv', index=False)
A.drop(columns=['D', 'P', 'F']).to_csv('r210_feature_annotation.csv', index=False)
print('features', len(A), 'tier counts', A.tier.value_counts().to_dict())
print('with D', (A.nD > 0).sum(), 'with P', (A.nP > 0).sum(), 'with F', (A.nF > 0).sum())
