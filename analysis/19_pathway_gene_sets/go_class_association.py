"""step28: class-matched GO association with quality rules (analysis protocol fixed on 2026-11-12 before the maize test; SHA-256 f400e7b6...).

Primary: maize CUBIC leaf. Supplementary: S1 Rice210 seed, S2 Rice210 leaf (post hoc).
Run with the maize-ml interpreter. Writes out/go_results.json and out/go_class_rows.csv.
"""
import os, sys, json, hashlib
from functools import lru_cache
import numpy as np
import pandas as pd

W28 = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W28, "out")
S24 = r"work/atlas/out/setup"
W26 = r"work/rice_bio"
D = r"maize_project"
OBO = r"data/cubic/external/rice210_resources/go-basic.obo"
NAMES = os.path.join(D, "reports/step17_20261104/replication/rice210_names/rice210_names_with_Gong2013_S1_20261112.csv")
SEED, NPERM = 20261128, 10000

MAIZE_CLASSES = {
    "amino_acid": ["Alanine", "Asparagine", "Aspartic acid", "beta-Alanine", "GABA", "Glutamic acid", "Glutamine", "Glycine",
                   "Homoserine", "Isoleucine", "Leucine", "Lysine", "Methionine", "Ornithine", "oxo-proline", "Phenylalanine",
                   "Pipecolic acid", "Proline", "Serine", "Threonine", "Valine"],
    "carbohydrate": ["Arabinose", "Cellobiose", "Fructose", "Galactinol", "Galactose", "Gentiobiose", "Glucose",
                     "Glucose-6-phosphate", "Maltose", "Methyl-glucopyranoside", "Myo-Inositol", "Raffinose", "Rhamnose",
                     "Sucrose", "Threitol", "Trehalose"],
    "organic_acid": ["Aconitic acid", "a-Ketoglutaric acid", "Citraconic acid", "Citramalace", "Citric acid", "Fumaric acid",
                     "Glyceric acid", "Isocitric acid", "Malic acid", "Malonic acid", "Oxalacetic acid", "Pyruvic acid",
                     "Succinic acid"],
}
MAIZE_SETS = {"amino_acid": ["GO:0006520"], "carbohydrate": ["GO:0005975"],
              "organic_acid": ["GO:0006099", "GO:0043648", "GO:0006090"]}
RICE_SETS = {"phenylpropanoid": ["GO:0009698", "GO:0009699"], "amino_acid": ["GO:0006520", "GO:0008652"],
             "lipid": ["GO:0006631", "GO:0006644"]}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def parse_obo(path):
    par, cur = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line == "[Term]":
            cur = {"p": []}; continue
        if line.startswith("["):
            cur = None; continue
        if cur is None:
            continue
        if line.startswith("id: GO:"):
            cur["id"] = line[4:]; par[cur["id"]] = cur["p"]
        elif line.startswith("is_a: "):
            cur["p"].append(line[6:16])
        elif line.startswith("relationship: part_of "):
            cur["p"].append(line[22:32])
        elif line == "is_obsolete: true" and "id" in cur:
            par.pop(cur["id"], None)
    return par


def zscore_cols(a):
    a = a - a.mean(axis=0)
    n = np.sqrt((a * a).sum(axis=0))
    n[n == 0] = np.inf
    return a / n


def residualize(a, order):
    z = (order - order.mean()) / order.std()
    B = np.column_stack([np.ones_like(z), z, z ** 2, z ** 3])
    coef, *_ = np.linalg.lstsq(B, a, rcond=None)
    return a - B @ coef


def abs_r(X, y):
    """|Pearson r| of every column of X with y, over rows where y is finite."""
    ok = np.isfinite(y)
    Xz = zscore_cols(X[ok]); yz = y[ok] - y[ok].mean(); yz = yz / np.sqrt((yz * yz).sum())
    return np.abs(Xz.T @ yz)


def dbal_test(a_md, labels, classes, rng):
    """a_md: compounds x sets (same order as classes). labels: class index per compound."""
    k = len(classes)
    def stat(lab):
        A = np.vstack([a_md[lab == c].mean(axis=0) for c in range(k)])
        diag = np.trace(A) / k
        return diag - (A.sum() - np.trace(A)) / (k * (k - 1)), A
    obs, A = stat(labels)
    null = np.array([stat(rng.permutation(labels))[0] for _ in range(NPERM)])
    p = (1 + int((null >= obs).sum())) / (NPERM + 1)
    rows = [dict(cls=classes[c], n=int((labels == c).sum()), matched=float(A[c, c]),
                 row_mean_other=float((A[c].sum() - A[c, c]) / (k - 1)), diag_minus_row=float(A[c, c] - (A[c].sum() - A[c, c]) / (k - 1)))
            for c in range(k)]
    return dict(D_bal=float(obs), p=p, null_q50=float(np.quantile(null, .5)), null_q95=float(np.quantile(null, .95))), rows, A


def disjoint(sets):
    from collections import Counter
    cnt = Counter(g for s in sets.values() for g in s)
    return {c: {g for g in s if cnt[g] == 1} for c, s in sets.items()}, sum(1 for v in cnt.values() if v > 1)


def maize(par):
    @lru_cache(None)
    def anc(t):
        s = {t}
        for p in par.get(t, []):
            s |= anc(p)
        return frozenset(s)
    md = json.load(open(os.path.join(S24, "CUBIC_leaf", "metadata.json"), encoding="utf-8"))
    X = np.load(os.path.join(S24, "CUBIC_leaf", "X.npy")).astype(np.float64)
    Y = np.load(os.path.join(S24, "CUBIC_leaf", "Y.npy")).astype(np.float64)
    order = np.load(os.path.join(S24, "CUBIC_leaf", "order.npy")).astype(np.float64)
    genes = np.array([g.split("_")[0] for g in md["gene_names"]])
    keep = np.median(X, axis=0) >= 1
    X, genes = X[:, keep], genes[keep]
    gm = pd.read_csv(os.path.join(D, "data/dl_graph/gene_go_membership.tsv.gz"), sep="\t")
    gm = gm[gm.gene_id.isin(set(genes))]
    terms_of = gm.groupby("gene_id").term_id.apply(lambda s: set().union(*[anc(t) for t in s if t in par]))
    raw = {c: {g for g, ts in terms_of.items() if any(t in ts for t in tl)} for c, tl in MAIZE_SETS.items()}
    sets, n_shared = disjoint(raw)
    classes = list(MAIZE_CLASSES)
    comp = md["compounds"]
    idx, lab = [], []
    for c, names in MAIZE_CLASSES.items():
        for n in names:
            idx.append(comp.index(n)); lab.append(classes.index(c))
    gidx = {g: i for i, g in enumerate(genes)}
    smem = [np.array(sorted(gidx[g] for g in sets[c])) for c in classes]
    res = {}
    for label, adj in [("order_adjusted", True), ("unadjusted", False)]:
        Xa = residualize(X, order) if adj else X
        a_md = []
        for j in idx:
            y = Y[:, j].copy()
            if adj:
                ok = np.isfinite(y); y[ok] = residualize(y[ok][:, None], order[ok])[:, 0]
            s = abs_r(Xa, y)
            a_md.append([s[m].mean() - s.mean() for m in smem])
        stat, rows, A = dbal_test(np.array(a_md), np.array(lab), classes, np.random.default_rng(SEED))
        res[label] = dict(stat=stat, rows=rows)
    return dict(n_lines=int(X.shape[0]), n_genes_universe=int(X.shape[1]), set_sizes_raw={c: len(v) for c, v in raw.items()},
                set_sizes_disjoint={c: len(v) for c, v in sets.items()}, genes_removed_shared=n_shared,
                class_sizes={c: len(v) for c, v in MAIZE_CLASSES.items()}, **res)


def rice(tissue):
    sys.path.insert(0, os.path.join(W26, "out", "scripts"))
    import rice_bio_gs2 as g2
    mdl = json.load(open(os.path.join(W26, "out", "setup", "Rice210", "metadata.json"), encoding="utf-8"))
    genes, cols, all_map, _, _ = g2.mapping(mdl)
    X = np.load(os.path.join(W26, "out", "setup", "Rice210", "X.npy"))[:, cols].astype(np.float64)
    if tissue == "seed":
        md = json.load(open(os.path.join(W26, "out", "setup", "Rice210_seed", "metadata.json"), encoding="utf-8"))
        Y = np.load(os.path.join(W26, "out", "setup", "Rice210_seed", "Y.npy")).astype(np.float64)
        assert md["ids"] == mdl["ids"]
    else:
        md, Y = mdl, np.load(os.path.join(W26, "out", "setup", "Rice210", "Y.npy")).astype(np.float64)
    nm = pd.read_csv(NAMES)
    nm = nm[nm.tissue.eq("seed" if tissue == "seed" else "flag_leaf")].copy()
    nm["final_name"] = nm.final_name.fillna("").astype(str).str.strip()
    nm = nm[nm.final_name.ne("")]
    ns = {}
    exec(open(os.path.join(W26, "inputs", "build_rice_bio_function_classes.py"), encoding="utf-8").read().split("def main")[0]
         .replace("os.path.dirname(os.path.abspath(__file__))", "''"), ns)
    def fcls(r):
        if r.final_name in ns["NAME_OVERRIDES"]:
            return ns["NAME_OVERRIDES"][r.final_name] or ""
        return ns["S1_TO_FUNCTION"].get(str(r.S1_class), "")
    nm["fc"] = nm.apply(fcls, axis=1)
    nm = nm[nm.S1_id_level.isin(["A", "B"]) & nm.fc.isin(list(RICE_SETS))]           # R1
    sizes = nm.fc.value_counts()
    classes = [c for c in RICE_SETS if sizes.get(c, 0) >= 10]                            # R3
    nm = nm[nm.fc.isin(classes)]
    go = json.load(open(os.path.join(W26, "inputs", "go_bp_sets_no_IEA.json")))          # R2
    gset = set(genes.rap)
    raw = {c: {g for t in RICE_SETS[c] for g in go.get(t, []) if g in gset} for c in classes}
    sets, n_shared = disjoint(raw)
    gi = {g: i for i, g in enumerate(genes.rap)}
    smem = [np.array(sorted(gi[g] for g in sets[c])) for c in classes]
    comp = md["compounds"]
    idx = [comp.index(f) for f in nm.feature_id]
    lab = np.array([classes.index(c) for c in nm.fc])
    a_md = []
    for j in idx:
        s = np.asarray(all_map @ abs_r(X, Y[:, j])).ravel()
        a_md.append([s[m].mean() - s.mean() for m in smem])
    stat, rows, A = dbal_test(np.array(a_md), lab, classes, np.random.default_rng(SEED))
    return dict(n_lines=int(X.shape[0]), n_genes_universe=int(len(genes)), set_sizes_raw={c: len(v) for c, v in raw.items()},
                set_sizes_disjoint={c: len(v) for c, v in sets.items()}, genes_removed_shared=n_shared,
                class_sizes={c: int((lab == i).sum()) for i, c in enumerate(classes)}, stat=stat, rows=rows)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    par = parse_obo(OBO)
    out = dict(protocol_sha256=(sha(os.path.join(W28, "protocol_go_replication_v1.md")) if os.path.exists(os.path.join(W28, "protocol_go_replication_v1.md")) else None), script_sha256=sha(__file__),
               primary_maize_cubic_leaf=maize(par), S1_rice_seed=rice("seed"), S2_rice_leaf_posthoc=rice("leaf"))
    m = out["primary_maize_cubic_leaf"]["order_adjusted"]["stat"]
    out["verdict_primary"] = "replicated" if m["p"] < 0.05 else "not replicated"
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "go_results.json"), "w"), indent=2)
    rows = []
    for k, v in [("maize_leaf_order_adjusted", out["primary_maize_cubic_leaf"]["order_adjusted"]),
                 ("maize_leaf_unadjusted", out["primary_maize_cubic_leaf"]["unadjusted"]),
                 ("rice_seed_S1", out["S1_rice_seed"]), ("rice_leaf_S2_posthoc", out["S2_rice_leaf_posthoc"])]:
        for r in v["rows"]:
            rows.append(dict(analysis=k, D_bal=v["stat"]["D_bal"], p=v["stat"]["p"], **r))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "go_class_rows.csv"), index=False)
    print(json.dumps({k: (v["stat"] if "stat" in v else {kk: vv["stat"] for kk, vv in v.items() if isinstance(vv, dict) and "stat" in vv})
                      for k, v in out.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
