"""A4 data preparation on the PC (light). Reads Data S1 (VCF) and Table S2 of media-1.xlsx.
Outputs (a4/data): a4_geno_int8.npy (271 x 46999, ALT dosage 0/1/2, -1 missing, rows in sorted-ID order),
a4_dev_Y.npz and a4_blind_Y.npz (rows in sorted-ID order within each set; arrays WW, WL, DELTA; names), a4_data_manifest.json.
The split file expectation_A4_split.csv was written and hashed before this script was first run."""
import gzip, hashlib, json, sys
import numpy as np, pandas as pd, openpyxl
D = 'data/cubic/external/r36_downloads/rice_flagleaf_biorxiv2026_figshare'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'a4/data'
sp = pd.read_csv('a4/expectation_A4_split.csv', dtype={'irgc': str})
ids = sp.irgc.tolist()
# genotypes
rows, hdr = [], None
with gzip.open(D + r'\Data S1.gz', 'rt') as fh:
    for ln in fh:
        if ln.startswith('##'): continue
        f = ln.rstrip('\n').split('\t')
        if ln.startswith('#CHROM'): hdr = f; continue
        gt = f[9:]
        rows.append([2 if g[:3] == '1/1' else 0 if g[:3] == '0/0' else 1 if g[:3] in ('0/1', '1/0') else -1 for g in gt])
G = np.array(rows, np.int8).T                      # lines x snps
gid = hdr[9:]
order = [gid.index(i) for i in ids]
G = G[order]
np.save(OUT + '/a4_geno_int8.npy', G)
snp = pd.DataFrame({'chrom': [], 'pos': []})
# Table S2
wb = openpyxl.load_workbook(D + r'\biorxiv_SI\media-1.xlsx', read_only=True, data_only=True)
rs = list(wb['Supplementary Table S2'].iter_rows(values_only=True))
h = rs[4]
assert h[0] == 'IRGC' and h[3] == 'Treatment'
mcols = [j for j in range(4, len(h)) if h[j] is not None]
assert len(mcols) == 89, len(mcols)
names = [str(h[j]).strip() for j in mcols]
def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan
T = {'WW': {}, 'WL': {}}
for r in rs[5:]:
    if r[0] is None: continue
    T[str(r[3]).strip()][str(r[0]).strip()] = [num(r[j]) for j in mcols]
assert len(T['WW']) == 271 and len(T['WL']) == 271
Y = {t: np.array([T[t][i] for i in ids], float) for t in ('WW', 'WL')}
Y['DELTA'] = Y['WL'] - Y['WW']
for nm, flag in (('dev', 'development'), ('blind', 'blind')):
    m = (sp.set == flag).to_numpy()
    np.savez(f'{OUT}/a4_{nm}_Y.npz', ids=np.array(sp.irgc[m]), names=np.array(names), WW=Y['WW'][m], WL=Y['WL'][m], DELTA=Y['DELTA'][m])
man = dict(n_lines=len(ids), n_snps=int(G.shape[1]), n_metabolites=len(names), geno_missing_fraction=float((G < 0).mean()),
           sha256={f: hashlib.sha256(open(OUT + '/' + f, 'rb').read()).hexdigest() for f in ('a4_geno_int8.npy', 'a4_dev_Y.npz', 'a4_blind_Y.npz')},
           vcf_ids_match=True)
json.dump(man, open(OUT + '/a4_data_manifest.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in man.items() if k != 'sha256'}))
