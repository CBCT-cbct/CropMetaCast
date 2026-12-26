# Canola enzyme-product checks (Supplementary Table 9n) redone: exact permutation p by full enumeration of the expected/other labelings;
# CYP79F1 and CYP79F2 have identical RIPR members (one test); BH and Holm over the distinct tests; one-sided random-gene null
# (10,000 random sets of expressed genes with the same member count, same in-fold |r| statistic), seed 20261208.
import numpy as np, json, itertools, pandas as pd
from scipy.stats import rankdata, binom
d = np.load("/r32/canola_data.npz"); X = np.asarray(d["X"], float); Y = np.asarray(d["Y"], float)
m = json.load(open("/r32/canola_meta.json", encoding="utf-8"))
comp = m["compounds"]; cls = m["compound_class"]; parts = m["parts_random"]; pgm = m["per_gene_members"]
E = np.where(((X > 0).mean(0) >= 0.5) & (X.std(0) > 0))[0]; print("expressed pool", len(E), flush=True)
def absr(cols):
    out = np.zeros((len(cols), len(comp)))
    for p in parts:
        tr = np.asarray(p["train"]); A = X[np.ix_(tr, cols)]
        for j in range(len(comp)):
            y = Y[tr, j]; ok = np.isfinite(y); a = A[ok] - A[ok].mean(0); s = np.sqrt((a * a).sum(0)); s[s == 0] = np.inf
            yy = y[ok] - y[ok].mean(); yy = yy / np.sqrt((yy * yy).sum()); out[:, j] += np.abs((a / s).T @ yy)
    return out / len(parts)
R = absr(E); pos = {g: i for i, g in enumerate(E)}; ci = {c: i for i, c in enumerate(comp)}
al = [c for c in comp if cls[c] == "aliphatic"]; ind = [c for c in comp if cls[c] == "indolic"]
tests = [("MAM1", ["Gluconapin", "Progoitrin", "Glucoraphanin", "Glucoerucin"], ["Glucobrassicanapin", "Gluconapoleiferin", "Glucoalyssin"]),
         ("MAM3", ["Glucobrassicanapin", "Gluconapoleiferin", "Glucoalyssin"], ["Gluconapin", "Progoitrin", "Glucoraphanin", "Glucoerucin"]),
         ("GS-OH", ["Progoitrin", "Gluconapoleiferin"], ["Gluconapin", "Glucobrassicanapin"])]
tests += [(g, ["4-Hydroxybrassicin", "4-Methoxyglucobrassicin", "Neoglucobrassicin"], ["Glucobrassicin"]) for g in ["CYP81F1", "CYP81F2", "CYP81F3", "CYP81F4", "IGMT1", "IGMT2"]]
tests += [(g, al, ind) for g in ["CYP79F1", "CYP79F2", "CYP83A1"]] + [(g, ind, al) for g in ["CYP79B2", "CYP79B3", "CYP83B1"]]
def st(v, ne):
    r = rankdata(v); return r[:ne].mean() - r[ne:].mean()
rng = np.random.default_rng(20261208); rows = []; seen = {}
for g, ex, ot in tests:
    if g not in pgm: rows.append(dict(gene=g, status="no RIPR members")); continue
    key = tuple(sorted(pgm[g])); mem = [pos[c] for c in pgm[g]]; cols = [ci[c] for c in ex + ot]; ne = len(ex)
    v = R[mem][:, cols].mean(0); obs = st(v, ne); r = rankdata(v)
    nul = np.array([r[list(c)].mean() - np.delete(r, list(c)).mean() for c in itertools.combinations(range(len(cols)), ne)])
    p_ex = float(np.mean(np.abs(nul) >= abs(obs) - 1e-9)); p_min = float(np.mean(np.abs(nul) >= np.abs(nul).max() - 1e-9))
    k = len(mem); RB = np.empty(10000)
    for b in range(10000):
        s = rng.choice(len(E), k, replace=False); RB[b] = st(R[s][:, cols].mean(0), ne)
    p_rand = float((1 + np.sum(RB >= obs - 1e-12)) / 10001)
    rows.append(dict(gene=g, n_members=k, n_expected=ne, n_other=len(ot), observed_rank_diff=obs, n_labelings=len(nul), p_exact=p_ex,
                     p_min_possible=p_min, p_random_genes=p_rand, frac_random_expected_direction=float(np.mean(RB > 0)),
                     duplicate_of=seen.get(key, ""), status="ok"))
    seen.setdefault(key, g)
D = pd.DataFrame(rows); ok = D[(D.status == "ok") & (D.duplicate_of == "")].copy()
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
def holm(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); h = np.empty(n); h[o] = np.maximum.accumulate(p[o] * (n - np.arange(n))); return np.minimum(h, 1)
ok["q_BH"] = bh(ok.p_exact); ok["p_Holm"] = holm(ok.p_exact); ok["q_BH_random_genes"] = bh(ok.p_random_genes)
D = D.merge(ok[["gene", "q_BH", "p_Holm", "q_BH_random_genes"]], on="gene", how="left")
D.to_csv("/work/out/r4fix/canola_A5_exact.csv", index=False)
n = len(ok); kpos = int((ok.observed_rank_diff > 0).sum())
print(D.round(5).to_string()); print("distinct tests", n, "expected direction", kpos, "one-sided sign test p", binom.sf(kpos - 1, n, 0.5))
