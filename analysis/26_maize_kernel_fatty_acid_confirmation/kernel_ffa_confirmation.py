"""kernel_ffa_confirmation.py -- confirmation of two label/model changes for the maize kernel fatty-acid
cards on new outer folds, against the released G stack on the same folds.

Arms (all evaluated against L1 test labels, i.e. the order-spline residual labels of the release):
  B   G_stack     L1 training labels  (released model: GBLUP + RKHS, NNLS stack)
  A1  G_stack_FE  L1                  (adds GBLUP_FE: in-fold P3D/EMMAX GWAS, MAF >= 0.05 on the fit rows,
                                       p < 4.155e-6, 2-Mb clumping and r2 < 0.1 within 10 Mb, <= 5 leads as
                                       unpenalised fixed effects; alpha by inner CV)          log2(O/L)
  A2  G_stack     L2 training labels  (REML order spline + run-day random intercept + GRM genetic
                                       effect, fitted on the training rows only)              log2(O/L)
  A3  G_stack_FE  L2                  (both changes; GWAS, fixed effects and stack on L2)       log2(O/L)
  A4  G_stack     L2                                                                          linoleic acid
Partitions: "release" = the stored release partitions (used only for the reproduction gates);
"new" = the same constructions with a new seed (random: shuffled KFold 5 outer x 3 inner; relatedness:
size-balanced Ward-25 cluster folds), with the same relatedness exclusion of outer-training lines.

Subcommands (run inside the analysis container):
  partitions  --set new --seed 20261201            write OUT/partitions_<set>_<scheme>.json
  fit         --set SET --scheme S --fold K        one outer fold, all arms; OUT/folds/<set>_<S>_<K>.npz
  assemble    --set SET                            OUT/preds_<set>/<arm>__<target>__<scheme>.csv
  stats       --protocol PROTOCOL.json             OUT/confirmation_contrasts.csv, adoption.json
Common options: --setup DIR --geno NPZ --kernel-code DIR --fe-source F --gwas-source F --l2-source F
                --stats-source F --core-source F --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.optimize import minimize, nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frozen_import import extract, sha256  # noqa: E402

TARGETS = ["log2(Oleic/Linoleic)", "Linoleic acid"]
FE_TARGET = "log2(Oleic/Linoleic)"
FE_THRESHOLD = 4.155e-6
ARMS = {"B": ("G_stack", "L1"), "A1": ("G_stack_FE", "L1"), "A2": ("G_stack", "L2"),
        "A3": ("G_stack_FE", "L2"), "A4": ("G_stack", "L2")}
ARM_TARGETS = {"B": TARGETS, "A1": [FE_TARGET], "A2": [FE_TARGET], "A3": [FE_TARGET], "A4": ["Linoleic acid"]}


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")  # unique per process (parallel fits)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
                   encoding="utf-8")
    tmp.replace(path)


class Runtime:
    """Data and unchanged method code. Records the SHA-256 of every input file."""

    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        os.environ["MAIZE_KERNEL_INPUTS"] = str(Path(a.setup))
        os.environ["MAIZE_KERNEL_OUT"] = str(self.out / "kernel_tmp")
        sys.path.insert(0, str(Path(a.kernel_code)))
        import kernel_models as km  # portable kernel G models (grid configurations)
        self.km = km
        self.plan = km.GridPlan(("v1.0",))
        setup = Path(a.setup)
        self.inputs = {}
        for name in ("kernel_data.npz", "grm_kernel.npy", "partitions_kernel_random.json", "partitions_kernel_genetic.json",
                     "clusters_kernel.csv", "bootstrap_weights_kernel.npy", "seed_acquisition_times_QC_only.csv"):
            self.inputs[name] = sha256(setup / name)
        for name, path in (("genotypes", a.geno), ("fe_source", a.fe_source), ("gwas_source", a.gwas_source),
                           ("l2_source", a.l2_source), ("stats_source", a.stats_source), ("core_source", a.core_source)):
            self.inputs[name] = sha256(path)
        with np.load(setup / "kernel_data.npz", allow_pickle=False) as z:
            self.d = {k: z[k] for k in z.files}
        self.ids = self.d["ids"].astype(str)
        self.K = np.load(setup / "grm_kernel.npy").astype(float)
        self.d["K"] = self.K
        meta = pd.read_csv(setup / "seed_acquisition_times_QC_only.csv").set_index("genotype")
        assert meta.index.is_unique
        meta = meta.loc[self.ids]
        days = pd.to_datetime(meta.acquisition_time).dt.strftime("%Y-%m-%d").fillna("NA").to_numpy(str)
        if np.any(days == "NA"):
            raise ValueError("L2 requires an acquisition day for every kernel line")
        self.d["days"] = days
        cl = pd.read_csv(setup / "clusters_kernel.csv")
        idcol = "line" if "line" in cl.columns else "genotype"
        cl = cl.set_index(idcol).loc[self.ids]
        self.ward25 = cl.ward25.to_numpy()
        self.W = np.load(setup / "bootstrap_weights_kernel.npy")
        # unchanged method code
        self.fe = extract("frozen_fe", a.fe_source, ["fe_grid", "clump"], dict(np=np, eigh=eigh))
        self.gw = extract("frozen_gwas", a.gwas_source, ["lmm_null", "gls_scan"])
        self.st = extract("frozen_stats", a.stats_source, ["bootstrap", "adjusted_p"], dict(np=np))
        self.core = extract("frozen_core", a.core_source, ["make_partitions", "order_basis"], dict(np=np))
        cache = self.out / "l2_cache"
        cache.mkdir(parents=True, exist_ok=True)
        l2 = extract("frozen_l2", a.l2_source, ["Cleaner"],
                     dict(np=np, hashlib=hashlib, CACHE=cache, eigh=eigh, cho_factor=cho_factor,
                          cho_solve=cho_solve, minimize=minimize))
        self.cleaner = l2.Cleaner(self.d, type("cc", (), {"order_basis": staticmethod(self.core.order_basis)}), "kernel")
        self.provenance = {m.__name__: m.__provenance__ for m in (self.fe, self.gw, self.st, self.core, l2)}
        self._G = None
        self._chrom = self._pos = None

    def genotypes(self):
        if self._G is None:
            with np.load(self.a.geno, allow_pickle=False) as z:
                lookup = {v: i for i, v in enumerate(z["ids"].astype(str))}
                rows = np.array([lookup[v] for v in self.ids])
                self._G = np.asarray(z["G"][rows], dtype=np.float32)
                cp = z["chrom_pos"]
                self._chrom, self._pos = cp[:, 0].astype(int), cp[:, 1].astype(int)
            assert self._G.shape == (len(self.ids), 90256)
        return self._G

    # ------------------------------------------------------------------ partitions
    def partitions(self, which, scheme):
        if which == "release":
            return self.km.read_parts("kernel", scheme)
        doc = json.loads((self.out / f"partitions_new_{scheme}.json").read_text(encoding="utf-8"))
        return [dict(outer=p["outer"], train=np.asarray(p["train"], int), test=np.asarray(p["test"], int),
                     inner=[(np.asarray(x, int), np.asarray(y, int)) for x, y in p["inner"]]) for p in doc["partitions"]]


def random_parts(n, seed):
    """The release construction of the random partition (shuffled KFold 5 outer, 3 inner, one seed)."""
    from sklearn.model_selection import KFold
    rows = np.arange(n)
    parts = []
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(rows)):
        inner = [(tr[x], tr[y]) for x, y in KFold(3, shuffle=True, random_state=seed).split(tr)]
        parts.append(dict(outer=k, train=tr, test=te, inner=inner))
    return parts


def cmd_partitions(rt, a):
    n = len(rt.ids)
    checks = {}
    # the constructions must reproduce the stored release partitions with the release seed
    for scheme in ("random", "genetic"):
        ref = rt.partitions("release", scheme)
        new = random_parts(n, 20261023) if scheme == "random" else rt.core.make_partitions(n, 20261023, groups=rt.ward25)
        same = all(np.array_equal(p["train"], q["train"]) and np.array_equal(p["test"], q["test"]) and
                   all(np.array_equal(x, u) and np.array_equal(y, v) for (x, y), (u, v) in zip(p["inner"], q["inner"]))
                   for p, q in zip(ref, new))
        checks[scheme] = bool(same)
    if not all(checks.values()):
        raise RuntimeError(f"partition constructions do not reproduce the release partitions: {checks}")
    for scheme in ("random", "genetic"):
        parts = random_parts(n, a.seed) if scheme == "random" else rt.core.make_partitions(n, a.seed, groups=rt.ward25)
        write_json(rt.out / f"partitions_new_{scheme}.json",
                   dict(seed=a.seed, scheme=scheme, ids=rt.ids.tolist(),
                        method=("shuffled KFold, outer 5, inner 3, one seed" if scheme == "random"
                                else "size-balanced Ward-25 cluster folds, outer 5, inner 3"),
                        partitions=[dict(outer=int(p["outer"]), train=p["train"].tolist(), test=p["test"].tolist(),
                                         inner=[(x.tolist(), y.tolist()) for x, y in p["inner"]]) for p in parts]))
    write_json(rt.out / "partitions_check.json", dict(release_constructions_reproduced=checks, new_seed=a.seed))
    log(f"partitions written; release constructions reproduced: {checks}")


# ---------------------------------------------------------------------- one outer fold, all arms
def fe_component(rt, K, G, tr, te, y, inner, g_alphas):
    """GBLUP_FE exactly as the tested code: GWAS and clumping on every actual fit set (inner and outer),
    fixed-effect GBLUP over the alpha grid, alpha by pooled inner MSE (ties: larger alpha)."""
    km_adapter = type("km", (), {"g_kernels": staticmethod(lambda K_, a_, b_: rt.km.g_kernels(K_, a_, b_, rt.km.H_GRID_V10))})
    scans = []

    def discover(rows, yy, scope):
        finite = np.isfinite(yy)
        effective, truth = rows[finite], yy[finite]
        raw = np.asarray(G[effective], dtype=np.float32)
        freq = np.nanmean(raw, axis=0) / 2
        keep = np.flatnonzero(np.minimum(freq, 1 - freq) >= .05)
        subK = K[np.ix_(effective, effective)]
        X = np.ones((len(effective), 1))
        null = rt.gw.lmm_null(truth, subK, X)
        assert null["mask"].all() and null["n"] == len(effective)
        partial = rt.gw.gls_scan(truth, raw[:, keep], subK, X, null=null)
        scan = {name: np.full(G.shape[1], np.nan) for name in partial}
        for name in partial:
            scan[name][keep] = partial[name]
        leads = rt.fe.clump(scan, G, effective, rt._chrom, rt._pos, FE_THRESHOLD)
        scans.append(dict(scope=scope, n_fit=int(len(effective)), n_maf_pass=int(len(keep)), h2=float(null["h2"]),
                          leads=[int(m) for m in leads], p=[float(scan["p"][m]) for m in leads]))
        return leads

    oof = np.full((len(g_alphas), len(tr)), np.nan)
    for i, (itr, iva) in enumerate(inner):
        leads = discover(tr[itr], y[itr], f"inner{i}")
        oof[:, iva] = rt.fe.fe_grid(km_adapter, K, tr[itr], tr[iva], y[itr], G, leads, g_alphas)
    valid = np.isfinite(y)
    losses = np.mean((oof[:, valid] - y[valid][None, :]) ** 2, axis=1)
    ai = min(range(len(losses)), key=lambda i: (losses[i], -g_alphas[i]))
    alpha = float(g_alphas[ai])
    leads = discover(tr, y, "outer")
    pred = rt.fe.fe_grid(km_adapter, K, tr, te, y, G, leads, [alpha])[0]
    return dict(pred=pred, inner_oof=oof[ai], alpha=alpha, inner_mse=float(losses[ai]), outer_leads=leads, scans=scans)


def cmd_fit(rt, a):
    path = rt.out / "folds" / f"{a.set}_{a.scheme}_{a.fold}.npz"
    if path.exists():
        log(f"exists: {path}")
        return
    km, K = rt.km, rt.K
    part = rt.partitions(a.set, a.scheme)[a.fold]
    base, te = part["train"], part["test"]
    tr = km.filter_outer(K, base, te, a.scheme)
    inner = km.make_inner_positions(tr, part["inner"])
    Ytr1 = km.labels(rt.d, TARGETS, tr, te, "L1")[0]
    Yte1 = km.labels(rt.d, TARGETS, base, te, "L1")[1]
    Ytr2 = rt.cleaner.matrix(TARGETS, tr, te, variant="L2", context=f"{a.set}/{a.scheme}/outer{a.fold}")[0]
    log(f"{a.set} {a.scheme} fold {a.fold}: train {len(tr)}/{len(base)}, test {len(te)}")
    arrays = dict(train=tr, base_train=base, test=te, y_train_L1=Ytr1, y_train_L2=Ytr2, y_test_L1=Yte1)
    comps = {}
    for lab, Ytr in (("L1", Ytr1), ("L2", Ytr2)):
        fit = km.fit_g_multi(K, tr, te, Ytr, inner, rt.plan)["v1.0"]
        stack, w, b = km.nnls_stack(fit["inner_oof"], fit["pred"], Ytr)
        comps[lab] = fit
        arrays[f"G_stack_{lab}"] = stack
        arrays[f"components_pred_{lab}"] = fit["pred"]
        arrays[f"components_oof_{lab}"] = fit["inner_oof"]
        arrays[f"weights_{lab}"] = w
        arrays[f"intercepts_{lab}"] = b
        arrays[f"selections_{lab}"] = np.array(json.dumps(fit["selections"], default=float))
    G = rt.genotypes()
    j = TARGETS.index(FE_TARGET)
    for lab, Ytr in (("L1", Ytr1), ("L2", Ytr2)):
        comp = fe_component(rt, K, G, tr, te, Ytr[:, j], inner, rt.km.G_ALPHAS_V10)
        fit = comps[lab]
        io = np.column_stack([fit["inner_oof"][:, j, :], comp["inner_oof"]])[:, None, :]
        po = np.column_stack([fit["pred"][:, j, :], comp["pred"]])[:, None, :]
        stack, w, b = km.nnls_stack(io, po, Ytr[:, [j]])
        arrays[f"G_stack_FE_{lab}"] = stack[:, 0]
        arrays[f"GBLUP_FE_pred_{lab}"] = comp["pred"]
        arrays[f"GBLUP_FE_oof_{lab}"] = comp["inner_oof"]
        arrays[f"FE_weights_{lab}"] = w[0]
        arrays[f"FE_intercept_{lab}"] = b[0]
        arrays[f"FE_info_{lab}"] = np.array(json.dumps(dict(alpha=comp["alpha"], inner_mse=comp["inner_mse"],
                                                            outer_leads=comp["outer_leads"], scans=comp["scans"])))
    arrays["l2_records"] = np.array(json.dumps(rt.cleaner.records, default=float))
    rt.cleaner.records = []
    km.safe_npz(path, **arrays)
    log(f"saved {path}")


def cmd_assemble(rt, a):
    rows = []
    dest = rt.out / f"preds_{a.set}"
    dest.mkdir(parents=True, exist_ok=True)
    for scheme in ("random", "genetic"):
        folds = [dict(np.load(rt.out / "folds" / f"{a.set}_{scheme}_{k}.npz", allow_pickle=False)) for k in range(5)]
        for arm, (family, lab) in ARMS.items():
            for target in ARM_TARGETS[arm]:
                j = TARGETS.index(target)
                frames = []
                for k, z in enumerate(folds):
                    if family == "G_stack":
                        pred = z[f"G_stack_{lab}"][:, j]
                    else:
                        pred = z[f"G_stack_FE_{lab}"]
                    frames.append(pd.DataFrame(dict(line=rt.ids[z["test"]], outer_fold=k, pred=pred, y_eval=z["y_test_L1"][:, j])))
                df = pd.concat(frames, ignore_index=True)
                assert df.line.is_unique and len(df) == len(rt.ids)
                df.to_csv(dest / f"{arm}__{rt.km.slug(target)}__{scheme}.csv", index=False, float_format="%.17g")
                rows.append(dict(arm=arm, family=family, training_labels=lab, target=target, scheme=scheme, n=len(df)))
    pd.DataFrame(rows).to_csv(dest / "index.csv", index=False)
    log(f"assembled {len(rows)} prediction files in {dest}")


def cmd_stats(rt, a):
    protocol = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    W = rt.W
    assert W.shape == (10000, len(rt.ids))
    src = rt.out / "preds_new"
    metrics, rows = [], []
    for c in protocol["contrasts"]:
        arm, base_arm, target, scheme = c["arm"], c["baseline"], c["target"], c["scheme"]
        fa = pd.read_csv(src / f"{arm}__{rt.km.slug(target)}__{scheme}.csv", float_precision="round_trip").set_index("line").loc[rt.ids]
        fb = pd.read_csv(src / f"{base_arm}__{rt.km.slug(target)}__{scheme}.csv", float_precision="round_trip").set_index("line").loc[rt.ids]
        assert np.allclose(fa.y_eval, fb.y_eval, rtol=0, atol=0, equal_nan=True)
        z = rt.st.bootstrap(fa.y_eval.to_numpy(), np.column_stack([fa.pred, fb.pred]), W)
        delta = z["R2_boot"][:, 0] - z["R2_boot"][:, 1]
        rows.append(dict(c, n=int(z["n"]), R2_arm=float(z["R2"][0]), R2_baseline=float(z["R2"][1]),
                         r_arm=float(z["r"][0]), r_baseline=float(z["r"][1]),
                         dR2=float(z["R2"][0] - z["R2"][1]), dR2_lo=float(np.percentile(delta, 2.5)),
                         dR2_hi=float(np.percentile(delta, 97.5)), p=float((1 + int((delta <= 0).sum())) / (len(delta) + 1))))
    df = pd.DataFrame(rows)
    df["p_holm"] = rt.st.adjusted_p(df.p.to_numpy(), "holm")
    rule = protocol["contrast_rule"]
    df["verdict"] = ["improvement" if (r.p_holm < rule["holm_alpha"] and r.dR2 >= rule["min_dR2"] and r.dR2_lo > 0)
                     else ("worse" if r.dR2_hi < 0 else "no clear change") for r in df.itertuples()]
    df.to_csv(rt.out / "confirmation_contrasts.csv", index=False, float_format="%.17g")
    # adoption: improvement in >= 1 partition and not worse in the other, per arm
    decisions = {}
    for (arm, target), g in df.groupby(["arm", "target"]):
        v = dict(zip(g.scheme, g.verdict))
        decisions[f"{arm}|{target}"] = dict(arm=arm, target=target, verdicts=v,
                                            passes=any(x == "improvement" for x in v.values()) and not any(x == "worse" for x in v.values()),
                                            min_dR2=float(g.dR2.min()))
    choice = {}
    for target, order in protocol["choice_order"].items():
        passing = {k: d for k, d in decisions.items() if d["target"] == target and d["passes"]}
        combo = [k for k in passing if passing[k]["arm"] == order["combination"]] if order.get("combination") else []
        if combo:
            chosen = passing[combo[0]]["arm"]
        else:
            singles = [d for d in passing.values() if d["arm"] in order["singles"]]
            chosen = max(singles, key=lambda d: d["min_dR2"])["arm"] if singles else "B"
        choice[target] = chosen
    write_json(rt.out / "adoption.json", dict(protocol_sha256=sha256(a.protocol), decisions=decisions, chosen=choice,
                                               inputs=rt.inputs, provenance=rt.provenance))
    log("adoption: " + json.dumps(choice))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["partitions", "fit", "assemble", "stats"])
    for opt in ("--setup", "--geno", "--kernel-code", "--fe-source", "--gwas-source", "--l2-source", "--stats-source",
                "--core-source", "--out"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--set", default="new", choices=["release", "new"])
    ap.add_argument("--scheme", default=None, choices=["random", "genetic"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--protocol", default=None)
    a = ap.parse_args()
    rt = Runtime(a)
    tag = {"fit": f"_{a.set}_{a.scheme}_{a.fold}", "assemble": f"_{a.set}"}.get(a.command, "")
    write_json(rt.out / f"inputs_{a.command}{tag}.json", dict(inputs=rt.inputs, provenance=rt.provenance, argv=sys.argv))
    {"partitions": cmd_partitions, "fit": cmd_fit, "assemble": cmd_assemble, "stats": cmd_stats}[a.command](rt, a)


if __name__ == "__main__":
    main()
