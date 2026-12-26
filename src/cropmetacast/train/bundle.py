"""Model files of cropmetacast.train in the layout of the released models record.

<models>/registry/datasets.json                      dataset entry (kind "trained")
<models>/registry/index_trained.json                 index of the cards
<models>/registry/cards/trained/<model id>.json      one model card per metabolite (release card fields)
<models>/models/trained/<dataset>/training_data.npz  training lines: G, T, metabolite values, kernel scaling
<models>/models/trained/<dataset>/references/        shared standardisation of ENET and KRR models
<models>/models/trained/<dataset>/bundles/<id>.npz   parameters of each final model

predict_card() recomputes the prediction of a trained model for new lines from these files; for the
lines predicted at training time it reproduces the stored predictions (tests/test_train.py). The core command
`cropmetacast predict --models-dir <train output>` uses these files through multispecies (dataset kind "trained").
No pickled objects are written or read.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _production as rl
from . import expectation as E
from . import reliability as R
from .pipeline import FAMILY_LABEL, FAMILY_LAYERS

CARD_VERSION = "1.0.0-trained"
NO_SIGNAL_MESSAGE = ("Random-split cross-validation shows no predictive signal for this metabolite from the provided layers "
                     "(genotype/transcriptome): out-of-fold predictions were no more accurate than the training-population mean "
                     "(R2 <= 0). The output is the mean of the training population and contains no information about differences "
                     "among lines; it cannot be used to rank or screen lines.")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe_id(s):
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(s))


def _u(x):
    return np.asarray([str(v) for v in x], dtype=str)


def _flatten(prefix, d, flat):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            _flatten(key + "__", v, flat)
        elif v is None:
            continue
        elif isinstance(v, str):
            flat[key] = np.asarray(v, dtype=str)
        else:
            flat[key] = np.asarray(v)


def _unflatten(z):
    out = {}
    for k in z.files:
        v = z[k]
        parts = k.split("__")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v.item() if v.ndim == 0 and v.dtype.kind in "fiub" else (str(v) if v.dtype.kind == "U" and v.ndim == 0 else v)
    return out


# ------------------------------------------------------------------------------------------ writing
def write_models(result, data, models_dir, dataset, species="", tissue="", population=""):
    """Write training data, references, bundles and cards; returns {metabolite: card}."""
    root = Path(models_dir)
    sub = f"models/trained/{safe_id(dataset)}"
    (root / sub / "bundles").mkdir(parents=True, exist_ok=True)
    (root / sub / "references").mkdir(parents=True, exist_ok=True)
    (root / "registry/cards/trained").mkdir(parents=True, exist_ok=True)
    tp = np.asarray(data.train_pos, np.int64)
    pos = {int(g): i for i, g in enumerate(tp)}
    G = np.asarray(data.G, float)
    Gt = G[tp]
    ks = result["kstate"]
    td = dict(ids_train=_u([data.ids[i] for i in tp]), G_train=Gt, marker_ids=_u(data.marker_ids),
              Y_train=result["Y"][tp], metabolites=_u(result["names"]), grm_kind=np.asarray(ks["kind"]),
              grm_gower=np.asarray(ks["gower"]))
    alleles = data.info.get("marker_alleles")
    if alleles is not None and len(alleles[0]) == len(data.marker_ids):
        # REF and ALT of each marker (VCF, PLINK, HapMap inputs): new genotype files are aligned by marker ID and
        # these alleles (swapped alleles flip the dosage, other alleles are missing), as for the released models
        td.update(marker_ref=_u(alleles[0]), marker_alt=_u(alleles[1]))
    if ks["kind"] == "standardized":
        td.update(grm_keep=ks["keep"], grm_mu=ks["mu"], grm_sd=ks["sd"], grm_m=np.asarray(ks["m"]))
    else:
        td.update(grm_fill=ks["fill"], grm_shift=ks["shift"], grm_denom=np.asarray(ks["denom"]))
    has_T = data.T is not None
    if has_T:
        T = np.asarray(data.T, float)
        st = rl.feature_state(T)
        cols = np.flatnonzero(st["keep"])
        if len(cols) == 0:
            cols = np.arange(T.shape[1])
        X, _ = rl.feature_matrix(T, np.arange(len(T)), st)
        Kraw = (X @ X.T) / X.shape[1]
        td.update(T_train=T[tp], gene_ids=_u(data.gene_ids), kt_cols=cols, kt_mean=st["mean"][cols],
                  kt_scale=st["scale"][cols], kt_p=np.asarray(X.shape[1]), kt_gower=np.asarray(E.gower_factor(Kraw)))
    td_path = root / sub / "training_data.npz"
    np.savez_compressed(td_path, **td)
    deps = {"data": dict(path=f"{sub}/training_data.npz", sha256=_sha(td_path), role="runtime")}

    finals = result["final"]
    fams = {finals[j]["selected"] for j in finals}
    if "ENET" in fams:
        Graw = G
        stg = rl.feature_state(Graw[tp])
        cg = np.flatnonzero(stg["keep"]) if stg["keep"].sum() else np.arange(Graw.shape[1])
        ref = dict(G_mean=stg["mean"][cg], G_scale=stg["scale"][cg], G_cols=cg)
        if has_T:
            stt = rl.feature_state(T[tp])
            ct = np.flatnonzero(stt["keep"]) if stt["keep"].sum() else np.arange(T.shape[1])
            ref.update(T_mean=stt["mean"][ct], T_scale=stt["scale"][ct], T_cols=ct)
            eg = rl.block_energy((Graw[tp][:, cg] - stg["mean"][cg]) / stg["scale"][cg])
            et = rl.block_energy((T[tp][:, ct] - stt["mean"][ct]) / stt["scale"][ct])
            ref.update(G_block_rescale=np.asarray(1.0 / np.sqrt(eg if eg > 1e-12 else 1.0)),
                       T_block_rescale=np.asarray(1.0 / np.sqrt(et if et > 1e-12 else 1.0)))
        p = root / sub / "references/ENET_reference.npz"
        np.savez_compressed(p, **ref)
        deps["ENET"] = dict(path=f"{sub}/references/ENET_reference.npz", sha256=_sha(p), role="runtime")
    if "KRR" in fams:
        stk = rl.feature_state(G[tp], floor=rl.KRR_VAR_FLOOR)
        ck = np.flatnonzero(stk["keep"]) if stk["keep"].sum() else np.arange(G.shape[1])
        p = root / sub / "references/KRR_reference.npz"
        np.savez_compressed(p, final_cols=ck, final_mean=stk["mean"][ck], final_scale=stk["scale"][ck])
        deps["KRR"] = dict(path=f"{sub}/references/KRR_reference.npz", sha256=_sha(p), role="runtime")

    def to_pos(rows):
        return np.asarray([pos[int(r)] for r in rows], np.int64)

    cards = {}
    index = []
    settings = result["settings"]
    for j, row in enumerate(result["table"]):
        rec = finals[j]
        params = json.loads(json.dumps({k: v for k, v in rec["params"].items()
                                        if not isinstance(v, (dict, np.ndarray))}))
        flat_src = {}
        for k, v in rec["params"].items():
            if isinstance(v, dict):
                vv = dict(v)
                if "final_train_rows" in vv:
                    vv["final_train_rows"] = to_pos(vv["final_train_rows"])
                flat_src[k] = vv
            elif k == "final_train_rows":
                flat_src[k] = to_pos(v)
            else:
                flat_src[k] = v
        flat = {}
        _flatten("", flat_src, flat)
        mid = f"{safe_id(dataset)}_{safe_id(row['metabolite'])}"
        bpath = root / sub / "bundles" / f"{mid}.npz"
        np.savez_compressed(bpath, **flat)
        bsha = _sha(bpath)
        fam = rec["selected"]
        layers = FAMILY_LAYERS.get(fam) or (["G", "T"] if has_T else ["G"])
        needed = ["data"] + (["ENET"] if fam == "ENET" else []) + (["KRR"] if fam == "KRR" else [])
        iv = row["interval"] or {}
        card = dict(
            card_version=CARD_VERSION, population=population or dataset,
            stage="As supplied by the user (not verified by the tool)", target=str(row["metabolite"]),
            feature_namespace=f"G: {len(data.marker_ids)} markers after quality control (training_data.npz marker_ids)"
                              + (f"; T: {len(data.gene_ids)} transcript features (gene_ids)" if has_T else ""),
            reference="Trained with cropmetacast train (release 1.0) on user-supplied data",
            normalization="G: VanRaden relationship matrix (" + settings["grm_method"] + ", Gower-scaled) for LIN-G/WK; "
                          "training-subset mean imputation and standardisation for ENET/KRR; T: training-subset z-scores.",
            external_validation="No independent external population validation.",
            output_unit=f"metabolite values as supplied (transform: {data.info.get('metabolite_transform', 'none')})",
            cv_metrics=dict(
                random=dict(R2=row["R2_random"], R2_lo=row["R2_random_lo"], R2_hi=row["R2_random_hi"], r=row["r_random"],
                            r_lo=row["r_random_lo"], r_hi=row["r_random_hi"],
                            source=f"random {settings['n_folds']}-fold cross-validation x {settings['n_repeats']} repeats enclosing model selection, outer out-of-fold predictions"),
                genetic=dict(R2=row["R2_genetic"], r=row["r_genetic"],
                             source=f"relatedness-based (Ward clusters on 10 principal components of K) {settings['n_folds']}-fold partition, outer out-of-fold predictions")),
            applicability_thresholds=dict(G_coverage_refuse_below=0.9, G_coverage_warn_below=0.98,
                                          T_coverage_refuse_below=0.9, T_coverage_warn_below=0.98,
                                          relatedness_loo_percentile=5, relatedness_threshold=result["loo_q05"]),
            conformal=iv, limitations=[
                "Applicable to lines of the training population or closely related material (see per-line reliability).",
                "The relatedness-based split is an internal population-structure split, not an external validation.",
                E.A1_NOTE],
            training_n={"G": int(row["N"])} | ({"T": int(row["N"])} if "T" in layers else {}),
            id=mid, species=species, species_key=str(species).lower(), dataset=dataset, tissue=tissue, tissue_label=tissue,
            selected_family=fam, model_label=FAMILY_LABEL[fam], bundle_type="production", input_layers=layers,
            bundle_path=f"{sub}/bundles/{mid}.npz", bundle_sha256=bsha,
            dependencies=[dict(path=f"{sub}/bundles/{mid}.npz", sha256=bsha, role="runtime")] + [deps[k] for k in needed],
            deployable=True, fallbacks=[],
            interval_method=("finite-sample CV+ half-width (rank ceil((n+1) x 0.9)) of the pooled outer out-of-fold absolute residuals"
                             if settings["interval"] == "rank" else
                             "90th percentile (interpolated) of the pooled outer out-of-fold absolute residuals"),
            interval_note="Calibrated on the training population; coverage may be lower for lines outside it.",
            no_predictive_signal=bool(row["no_predictive_signal"]),
            signal_check=dict(rule="random-split cross-validation R2 <= 0 (out-of-fold predictions no better than the training mean)",
                              statistic="cv_metrics.random.R2", threshold=0.0, value=row["R2_random"],
                              checked=date.today().isoformat(),
                              constant_prediction_check=dict(rule="prediction SD over the training lines < 1e-6 x SD of the training labels",
                                                             prediction_sd_over_trait_sd=row["prediction_sd_over_trait_sd"],
                                                             is_constant=row["constant_prediction"])),
            expectation=dict(h2=row["h2"], h2_at_grid_edge=row["h2_at_grid_edge"], N=row["N"], M_e=row["M_e"], E_D=row["E_D"],
                             A1_reference=row["A1"], note=E.A1_NOTE),
            reliability=dict(basis=row["reliability_basis"], method="1 - PEV/(sigma_g2 K_ii) of the GBLUP model (exact for LIN-G and WK)",
                             delta_LIN_G=rec["lin_g"]["delta"]),
            selection_votes=row["selection_votes"], params_scalar=params,
            trained=dict(tool="cropmetacast train", settings=settings))
        if row["no_predictive_signal"]:
            card["no_predictive_signal_detail"] = dict(training_mean=row["training_mean"], message=NO_SIGNAL_MESSAGE)
        card = json.loads(json.dumps(card, default=_jsonable))
        (root / "registry/cards/trained" / f"{mid}.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        index.append(dict(id=mid, card_path=f"registry/cards/trained/{mid}.json", dataset=dataset, target=row["metabolite"],
                          family=fam, tissue=tissue, input_layers=layers, deployable=True, R2=row["R2_random"],
                          no_predictive_signal=bool(row["no_predictive_signal"])))
        cards[row["metabolite"]] = card
    from ..multispecies import species_key, tissue_key
    sp, ts = species_key(species), tissue_key(tissue)
    entry = dict(species=sp, species_label=(sp if sp != "unknown" else "the training species"), kind="trained",
                 tissue=ts, tissue_label=(tissue or "not recorded"), population=population or dataset,
                 layers=["G", "T"] if has_T else ["G"], g_kernel=("stdlinear_gower" if ks["kind"] == "standardized" else "vanraden_gower"),
                 platform={"G": f"{dataset} markers (training_data.npz marker_ids)",
                           "T": f"{dataset} expression features (training_data.npz gene_ids)"},
                 files=deps, training_n=int(len(tp)), n_features={"G": len(data.marker_ids)} | ({"T": len(data.gene_ids)} if has_T else {}),
                 relatedness_loo_q05=result["loo_q05"],
                 expression_scale=data.info.get("expression_scale"),
                 genotype_source=data.info.get("genotype_source"))
    dpath = root / "registry/datasets.json"
    existing = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
    existing[dataset] = entry
    dpath.write_text(json.dumps(existing, indent=2, default=_jsonable), encoding="utf-8")
    (root / "registry/index_trained.json").write_text(json.dumps(dict(schema_version="1.0", models=index), indent=2,
                                                               default=_jsonable), encoding="utf-8")
    return cards


def _jsonable(x):
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


# ------------------------------------------------------------------------------------------ prediction
def _load(models_dir, card, role):
    root = Path(models_dir)
    for dep in card["dependencies"]:
        if dep["path"].endswith(role):
            p = root / dep["path"]
            if _sha(p) != dep["sha256"]:
                raise ValueError("SHA256 mismatch for model file " + dep["path"])
            with np.load(p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
    raise KeyError(role)


def _kg_cross(td, G_new):
    st = dict(kind=str(td["grm_kind"]), gower=float(td["grm_gower"]))
    if st["kind"] == "standardized":
        st.update(keep=td["grm_keep"].astype(bool), mu=td["grm_mu"], sd=td["grm_sd"], m=int(td["grm_m"]))
    else:
        st.update(fill=td["grm_fill"], shift=td["grm_shift"], denom=float(td["grm_denom"]))
    return E.cross_kernel(st, td["G_train"], G_new)


def _kt_cross(td, T_new):
    cols, mu, sc = td["kt_cols"], td["kt_mean"], td["kt_scale"]

    def z(X):
        x = np.asarray(X, float)[:, cols]
        return (np.where(np.isfinite(x), x, mu) - mu) / sc
    A, B = z(td["T_train"]), z(T_new)
    s = float(td["kt_p"]) * float(td["kt_gower"])
    return (B @ A.T) / s, np.einsum("ij,ij->i", B, B) / s


def _ridge_component(td, comp, T_new):
    rows = np.asarray(comp["final_train_rows"], np.int64)
    y = np.asarray(comp["y_train"], float)
    stack = np.vstack([np.asarray(td["T_train"], float)[rows], np.asarray(T_new, float)])
    a, b = np.arange(len(rows)), np.arange(len(rows), len(stack))
    Xa, Xb, _ = rl.standardize_pair(stack, a, b)
    m = np.isfinite(y)
    return rl.DualRidgePath(Xa, Xb, m).path(y[m], [float(comp["frac"])])[0]


def _gblup_component(Kx, comp):
    return float(comp["beta0"]) + Kx[:, np.asarray(comp["final_train_rows"], np.int64)] @ np.asarray(comp["alpha"], float)


def predict_card(models_dir, card, G=None, T=None, with_reliability=True):
    """Predictions (and 90% bounds, per-line reliability and relatedness) of one trained model for new lines.
    G, T: lines x features in the order of training_data.npz (marker_ids, gene_ids)."""
    td = _load(models_dir, card, "training_data.npz")
    b = load_trained_bundle(models_dir, card)
    fam = card["selected_family"]
    if G is None and (fam != "LIN-T" or with_reliability):
        raise ValueError("This model needs genotype input.")
    KGx = KGd = None
    if G is not None:
        G = np.asarray(G, float)
        if G.ndim != 2 or G.shape[1] != td["G_train"].shape[1]:
            raise ValueError(f"G must have {td['G_train'].shape[1]} markers in the order of marker_ids.")
        KGx, KGd = _kg_cross(td, G)
    KTx = KTd = None
    if "T" in card["input_layers"] or (fam == "ENET" and "T_train" in td):
        if T is None:
            raise ValueError("This model needs transcriptome input.")
        T = np.asarray(T, float)
        KTx, KTd = _kt_cross(td, T)
    if fam == "LIN-G":
        pred = _gblup_component(KGx, b)
    elif fam == "WK":
        w = float(b["w"])
        pred = _gblup_component(w * KGx + (1 - w) * KTx, b)
    elif fam == "LIN-T":
        pred = _ridge_component(td, b, T)
    elif fam in ("LIN-GT", "BLEND"):
        pg = _gblup_component(KGx, b["component_G"])
        pt = _ridge_component(td, b["component_T"], T)
        pred = (float(b["b0"]) + float(b["wT"]) * pt + float(b["wG"]) * pg) if fam == "LIN-GT" else \
            float(b["w"]) * pg + (1 - float(b["w"])) * pt
    elif fam == "ENET":
        ref = _load(models_dir, card, "ENET_reference.npz")
        xg = G[:, ref["G_cols"]]
        X = (np.where(np.isfinite(xg), xg, ref["G_mean"]) - ref["G_mean"]) / ref["G_scale"]
        if "T_cols" in ref:
            xt = T[:, ref["T_cols"]]
            Xt = (np.where(np.isfinite(xt), xt, ref["T_mean"]) - ref["T_mean"]) / ref["T_scale"]
            X = np.concatenate([X * float(ref["G_block_rescale"]), Xt * float(ref["T_block_rescale"])], axis=1)
        pred = float(b["intercept"]) + X @ np.asarray(b["coef"], float)
    elif fam == "KRR":
        ref = _load(models_dir, card, "KRR_reference.npz")
        cols, mu, sd = ref["final_cols"], ref["final_mean"], ref["final_scale"]
        rows = np.asarray(b["final_train_rows"], np.int64)
        tr = np.asarray(td["G_train"], float)[np.ix_(rows, cols)]
        Xa = (np.where(np.isfinite(tr), tr, mu) - mu) / sd
        xb = G[:, cols]
        Xb = (np.where(np.isfinite(xb), xb, mu) - mu) / sd
        K = rl._rbf_from_sqdist(rl._sqdist(Xb, Xa), float(b["gamma"]))
        pred = K @ np.asarray(b["dual_coef"], float) + float(b["y_train_mean"])
    else:
        raise ValueError("Unsupported model family " + fam)
    out = dict(model_id=card["id"], prediction_model=np.asarray(pred, float))
    n = len(out["prediction_model"])
    if card.get("no_predictive_signal"):
        out["prediction"] = np.full(n, float(card["no_predictive_signal_detail"]["training_mean"]))
        out["no_predictive_signal"] = True
        out["lower_90"] = out["upper_90"] = np.full(n, np.nan)
    else:
        out["prediction"] = out["prediction_model"]
        q = (card.get("conformal") or {}).get("q90")
        out["lower_90"] = out["prediction"] - q if q is not None else np.full(n, np.nan)
        out["upper_90"] = out["prediction"] + q if q is not None else np.full(n, np.nan)
        out["no_predictive_signal"] = False
    if with_reliability:
        Ytr = np.asarray(td["Y_train"], float)
        mets = [str(x) for x in td["metabolites"]]
        y = Ytr[:, mets.index(card["target"])]
        if fam == "WK":
            rows = np.asarray(b["final_train_rows"], np.int64)
            n = len(td["G_train"])
            KG_tt = _kg_cross(td, td["G_train"])[0]
            KT_tt = _kt_cross(td, td["T_train"])[0]
            w = float(b["w"])
            Kw = w * KG_tt + (1 - w) * KT_tt
            rel = R.gblup_reliability(Kw[np.ix_(rows, rows)], (w * KGx + (1 - w) * KTx)[:, rows], w * KGd + (1 - w) * KTd,
                                      float(b["delta"]))
        else:
            KG_tt = _kg_cross(td, td["G_train"])[0]
            rows = np.flatnonzero(np.isfinite(y))
            delta = float(card["reliability"]["delta_LIN_G"])
            rel = R.gblup_reliability(KG_tt[np.ix_(rows, rows)], KGx[:, rows], KGd, delta)
        out["reliability"] = rel
        out["reliability_basis"] = card["reliability"]["basis"]
        KG_tt = _kg_cross(td, td["G_train"])[0]
        out.update(R.relatedness_indices(KGx, KGd, np.diag(KG_tt),
                                         loo_q05=card["applicability_thresholds"]["relatedness_threshold"]))
    return out


# ------------------------------------------------------------------------------------------ use by the core tool
def load_trained_bundle(models_dir, card):
    """Parameters of one trained model (checksum-verified .npz, nested keys restored)."""
    p = Path(models_dir) / card["bundle_path"]
    if card.get("bundle_sha256") and _sha(p) != card["bundle_sha256"]:
        raise ValueError("SHA256 mismatch for model file " + card["bundle_path"])
    with np.load(p, allow_pickle=False) as z:
        return _unflatten(z)


@lru_cache(maxsize=2)
def _training_data_at(path, sha256, mtime_ns):
    if _sha(path) != sha256:
        raise ValueError("SHA256 mismatch for model file " + str(path))
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def training_data(dataset):
    """training_data.npz of a trained dataset of the current models folder (checksum-verified, cached)."""
    from .. import multispecies as ms
    from ..config import MODELS_DIR
    entry = ms.datasets()[dataset]["files"]["data"]
    path = Path(MODELS_DIR) / entry["path"]
    return _training_data_at(str(path), entry["sha256"], path.stat().st_mtime_ns)


def _grm_state(td):
    st = dict(kind=str(td["grm_kind"]), gower=float(td["grm_gower"]))
    if st["kind"] == "standardized":
        st.update(keep=td["grm_keep"].astype(bool), mu=td["grm_mu"], sd=td["grm_sd"], m=int(td["grm_m"]))
    else:
        st.update(fill=td["grm_fill"], shift=td["grm_shift"], denom=float(td["grm_denom"]))
    return st


def trained_state(dataset):
    """Kernel state of a trained dataset in the form of multispecies.dataset_state (kind "trained"): the
    relationship of new lines with the training lines is computed exactly as at training (expectation.cross_kernel)."""
    td = training_data(dataset)
    G = np.asarray(td["G_train"], float)
    grm = _grm_state(td)
    K = E.cross_kernel(grm, G, G)[0]
    return dict(G=G, KG=dict(kind="trained", grm=grm, G_ref=G, K=K))


def marker_table(dataset):
    """Marker IDs of a trained dataset and, when the training genotypes came from VCF/PLINK/HapMap, their REF/ALT."""
    td = training_data(dataset)
    ids = [str(x) for x in td["marker_ids"]]
    if "marker_ref" in td:
        return ids, [str(x) for x in td["marker_ref"]], [str(x) for x in td["marker_alt"]]
    return ids, None, None


def gene_ids(dataset):
    td = training_data(dataset)
    return [str(x) for x in td["gene_ids"]] if "gene_ids" in td else []


def sites_table(dataset, folder):
    """The markers of a trained dataset as a site table (chrom, pos, id, ref, alt) for cropmetacast.prepare, so that
    raw reads of new lines are genotyped at the training markers. Needs marker IDs of the form chrom_pos (as read
    from VCF, PLINK or HapMap) and their alleles."""
    ids, ref, alt = marker_table(dataset)
    if ref is None:
        raise ValueError("The training genotypes of this dataset had no alleles (table or NPZ input), so raw reads "
                         "cannot be genotyped at its markers; give a genotype file (VCF, PLINK, HapMap or table).")
    rows = []
    for m, r, a in zip(ids, ref, alt):
        chrom, _, pos = m.rpartition("_")
        if not chrom or not pos.isdigit():
            raise ValueError(f"Marker {m} has no chromosome and position; raw reads cannot be genotyped at it.")
        rows.append((chrom, int(pos), m, r, a))
    import pandas as pd
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"model_sites_{safe_id(dataset)}.csv"
    pd.DataFrame(rows, columns=["chrom", "pos", "id", "ref", "alt"]).to_csv(path, index=False)
    return path


def trained_reliabilities(cards, G, T=None):
    """Per-line reliability of trained models of one dataset for new lines G (T): exact for LIN-G and WK, GBLUP
    proxy for the other model types (card field reliability.basis). Kernels and eigendecompositions are computed
    once and shared by the models; the values equal those of predict_card(with_reliability=True)."""
    from ..config import MODELS_DIR
    root = Path(MODELS_DIR)
    td = _load(root, cards[0], "training_data.npz")
    KG_tt = _kg_cross(td, td["G_train"])[0]
    KGx, KGd = _kg_cross(td, np.asarray(G, float))
    kt = {}
    mets = [str(x) for x in td["metabolites"]]
    Ytr = np.asarray(td["Y_train"], float)
    engines, values, bases = {}, [], []
    for card in cards:
        fam = card["selected_family"]
        if fam == "WK":
            if T is None:
                values.append(None)
                bases.append("not available")
                continue
            if not kt:
                kt["tt"] = _kt_cross(td, td["T_train"])[0]
                kt["x"], kt["d"] = _kt_cross(td, np.asarray(T, float))
            b = load_trained_bundle(root, card)
            rows = np.asarray(b["final_train_rows"], np.int64)
            w = float(b["w"])
            key = ("WK", w, rows.tobytes())
            if key not in engines:
                Kw = w * KG_tt + (1 - w) * kt["tt"]
                eng = R.PEVEngine(Kw[np.ix_(rows, rows)])
                engines[key] = (eng, eng.project((w * KGx + (1 - w) * kt["x"])[:, rows]))
            eng, A = engines[key]
            values.append(eng.reliability(A, w * KGd + (1 - w) * kt["d"], float(b["delta"])))
        else:
            y = Ytr[:, mets.index(card["target"])]
            rows = np.flatnonzero(np.isfinite(y))
            key = ("G", rows.tobytes())
            if key not in engines:
                eng = R.PEVEngine(KG_tt[np.ix_(rows, rows)])
                engines[key] = (eng, eng.project(KGx[:, rows]))
            eng, A = engines[key]
            values.append(eng.reliability(A, KGd, float(card["reliability"]["delta_LIN_G"])))
        bases.append(card["reliability"]["basis"])
    return values, bases
