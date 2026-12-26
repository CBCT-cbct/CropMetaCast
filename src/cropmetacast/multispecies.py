"""Rice and canola final models (bundle type 'production') behind the maize tool-layer interface.

Self-contained numerics (no analysis script is imported or executed): kernels and feature
standardisation are rebuilt from the checksum-verified training matrices exactly as at fit time, so a
training line passed in as a "new" sample reproduces the fit-time prediction.

Inputs here are matrices already aligned to the model feature order (docs/inputs.md); readers.py aligns
genotype and expression files by position or identifier, and oneclick.py runs all usable models at once.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from .config import REGISTRY_DIR, resolve, card_file

BUNDLE_TYPE = "production"
# index files of the registry; index_trained.json is written by cropmetacast train (models trained on a user's own
# population, dataset kind "trained"), so a models folder written by train can be used like the released one
SPECIES_INDEX = {"rice": "index_rice.json", "canola": "index_canola.json", "trained": "index_trained.json"}
_RANK = {"OK": 0, "WARN": 1, "REFUSE": 2}
_SPECIES = {"rice": {"rice", "oryza sativa", "oryza_sativa", "水稻", "稻"},
            "canola": {"canola", "rapeseed", "brassica napus", "brassica_napus", "油菜", "甘蓝型油菜"},
            "maize": {"maize", "corn", "zea mays", "zea_mays", "玉米"}}
RNASEQ_SOURCE = "rnaseq_same_snp_set"
NO_SIGNAL_FLAG = "not_predictable_from_provided_layers"
NO_SIGNAL_ZH = ("Not predictable: random-split cross-validation shows no predictive ability for this metabolite from the "
                "supplied layers (genotype/transcriptome): the cross-validated predictions were no more accurate than the "
                "training-population mean (R2 <= 0). The output is the mean of the training population and carries no "
                "information on differences between lines; do not use it to rank or select lines.")
_RUN_CACHE = None


class run_cache:
    """Within this context (used by cropmetacast predict --species), quantities that depend only on a read-only input matrix
    (cross-kernels with the training lines, standardised inputs, squared distances) are computed once and
    reused by every model of a dataset; the arithmetic is the same as without the cache."""

    def __enter__(self):
        global _RUN_CACHE
        self._previous = _RUN_CACHE
        _RUN_CACHE = {}
        return self

    def __exit__(self, *exc):
        global _RUN_CACHE
        _RUN_CACHE = self._previous
        return False


def cached(key, array, compute):
    """compute() once per (key, input matrix) inside run_cache; otherwise compute() every time."""
    if _RUN_CACHE is None or not isinstance(array, np.ndarray) or array.flags.writeable:
        return compute()
    full = tuple(key) + (id(array),)
    if full not in _RUN_CACHE:
        _RUN_CACHE[full] = (array, compute())          # holding the array keeps its id valid
    return _RUN_CACHE[full][1]


# ------------------------------------------------------------------ registry side
def is_production(card) -> bool:
    return isinstance(card, dict) and card.get("bundle_type") == BUNDLE_TYPE


def is_trained(card) -> bool:
    """A card written by cropmetacast train (its dataset has kind "trained" in registry/datasets.json)."""
    if not isinstance(card, dict):
        return False
    if isinstance(card.get("trained"), dict):
        return True
    return datasets().get(card.get("dataset"), {}).get("kind") == "trained"


def species_key(value) -> str:
    name = str(value or "").lower().strip()
    for key, names in _SPECIES.items():
        if name in names:
            return key
    return "unknown" if name in {"", "unknown", "未知", "不确定", "none"} else name


def tissue_key(value) -> str:
    name = str(value or "").lower().strip().replace("-", " ").replace("_", " ")
    if name in {"", "unknown", "未知", "none"}:
        return "unknown"
    if "flag" in name or "旗叶" in name:
        return "flag_leaf"
    if any(x in name for x in ("seedling", "shoot", "地上部", "幼苗")):
        return "seedling_shoot"
    if any(x in name for x in ("grain", "seed", "kernel", "籽粒", "种子")):
        return "grain"
    if "leaf" in name or "叶" in name:
        return "leaf"
    return name


def _stamp(path: Path):
    """Cache key of a registry file: its path and modification time (the models folder can change at run time)."""
    try:
        return str(path), path.stat().st_mtime_ns
    except OSError:
        return str(path), None


@lru_cache(maxsize=8)
def _datasets_at(path: str, mtime) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if mtime is not None else {}


def datasets() -> dict:
    return _datasets_at(*_stamp(Path(REGISTRY_DIR) / "datasets.json"))


datasets.cache_clear = _datasets_at.cache_clear


@lru_cache(maxsize=16)
def _index_at(path: str, mtime) -> dict:
    if mtime is None:
        return {}
    return {m["id"]: m for m in json.loads(Path(path).read_text(encoding="utf-8"))["models"]}


def _index(species: str) -> dict:
    return _index_at(*_stamp(Path(REGISTRY_DIR) / SPECIES_INDEX[species]))


_index.cache_clear = _index_at.cache_clear


def summaries(species: str) -> list:
    """Index rows (id, dataset, family, target, tissue, input_layers, deployable, R2); species rice, canola or
    trained (models written by cropmetacast train)."""
    if species not in SPECIES_INDEX:
        raise ValueError("Species must be rice or canola (or trained, for models written by cropmetacast train).")
    return list(_index(species).values())


def get_card(model_id: str) -> dict:
    for species in SPECIES_INDEX:
        entry = _index(species).get(model_id)
        if entry is not None:
            return json.loads(card_file(entry["card_path"]).read_text(encoding="utf-8"))
    raise KeyError(model_id)


def list_cards(species: str) -> list:
    return [json.loads(card_file(m["card_path"]).read_text(encoding="utf-8")) for m in summaries(species)]


def list_models(species, dataset=None, family=None, target=None, deployable=None, offset=0, limit=20,
                predictive_signal=None) -> dict:
    rows = summaries(species)
    if predictive_signal is not None:
        rows = [r for r in rows if (not r.get("no_predictive_signal", False)) == bool(predictive_signal)]
    if dataset:
        rows = [r for r in rows if r["dataset"] == dataset]
    if family:
        rows = [r for r in rows if r["family"] == family]
    if target:
        rows = [r for r in rows if target.casefold() in r["target"].casefold()]
    if deployable is not None:
        rows = [r for r in rows if bool(r["deployable"]) == bool(deployable)]
    return dict(models=rows[offset:offset + limit], total=len(rows), offset=offset,
                next_offset=offset + limit if offset + limit < len(rows) else None)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=4096)
def _checked(path, expected, size, mtime_ns):
    if _sha256(path) != expected:
        raise ValueError("Model file checksum (SHA-256) mismatch: " + path)


def _verify(entry: dict) -> str:
    path = resolve(entry["path"])
    stat = path.stat()
    _checked(str(path), entry["sha256"], stat.st_size, stat.st_mtime_ns)
    return str(path)


def _numeric(path, keys=None) -> dict:
    """Numeric / fixed-width arrays only; object arrays are never unpickled."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys if keys is not None else data.files)}


# ------------------------------------------------------------------ training state
def _gower_scale(K) -> float:
    n = len(K)
    P = np.eye(n) - 1.0 / n
    scale = np.trace(P @ K @ P) / (n - 1)
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Training kernel matrix is degenerate; cannot normalize.")
    return float(scale)


def _vanraden_state(G, gower: bool) -> dict:
    G = np.asarray(G, float)
    col_mean = np.nanmean(G, axis=0)
    bad = ~np.isfinite(G)
    if bad.any():
        G = G.copy()
        ii, jj = np.where(bad)
        G[ii, jj] = col_mean[jj]
    p = np.clip(col_mean / 2.0, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    denom = 2.0 * np.sum(p * (1 - p))
    K = (Z @ Z.T) / denom
    scale = _gower_scale(K) if gower else 1.0
    return dict(kind="vanraden", fill=col_mean, shift=2 * p, Z=Z, denom=denom, scale=scale,
                K=K / scale if gower else K)


def _stdlinear_state(X, gower: bool, rice_rule: bool) -> dict:
    X = np.asarray(X, float)
    mean = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    if rice_rule:
        mean = np.where(np.isfinite(mean), mean, 0.0)
        keep = np.isfinite(sd) & (sd > 1e-8)
    else:
        keep = sd > 1e-8
    cols = np.flatnonzero(keep)
    if len(cols) == 0 and rice_rule:
        cols, sd = np.arange(X.shape[1]), np.ones(X.shape[1])
    mu, sc = mean[cols], sd[cols]
    Z = (np.where(np.isfinite(X[:, cols]), X[:, cols], mu) - mu) / sc
    K = (Z @ Z.T) / Z.shape[1]
    scale = _gower_scale(K) if gower else 1.0
    return dict(kind="stdlinear", cols=cols, mu=mu, sc=sc, Z=Z, scale=scale, K=K / scale if gower else K)


def _cross(state: dict, new) -> np.ndarray:
    new = np.asarray(new, float)
    if state["kind"] == "trained":                     # relationship matrix of cropmetacast train
        from .train.expectation import cross_kernel
        return cross_kernel(state["grm"], state["G_ref"], new)[0]
    if state["kind"] == "vanraden":
        Zn = np.where(np.isfinite(new), new, state["fill"]) - state["shift"]
        K = (Zn @ state["Z"].T) / state["denom"]
    else:
        x = new[:, state["cols"]]
        Zn = (np.where(np.isfinite(x), x, state["mu"]) - state["mu"]) / state["sc"]
        K = (Zn @ state["Z"].T) / state["Z"].shape[1]
    return K / state["scale"] if state["scale"] != 1.0 else K


def dataset_state(name: str) -> dict:
    """Checksum-verified training matrices and kernel state for one dataset (one cached at a time)."""
    return _dataset_state_at(str(REGISTRY_DIR), name)


@lru_cache(maxsize=1)
def _dataset_state_at(registry: str, name: str) -> dict:
    d = datasets()[name]
    files = d["files"]
    state = dict(name=name, meta=d)
    if d["kind"] == "trained":
        from .train.bundle import trained_state
        state.update(trained_state(name))
    elif d["kind"] == "rice":
        keys = ["G_raw"] + (["T_raw"] if "T" in d["layers"] else [])
        z = _numeric(_verify(files["data"]), keys)
        state["G"] = z["G_raw"].astype(float)
        state["KG"] = (_vanraden_state(state["G"], True) if d["g_kernel"] == "vanraden_gower"
                       else _stdlinear_state(state["G"], True, True))
        if "T" in d["layers"]:
            state["T"] = z["T_raw"].astype(float)
            state["KT"] = _stdlinear_state(state["T"], True, True)
    else:
        state["G"] = _numeric(_verify(files["shared_G"]), ["G"])["G"]
        state["T"] = _numeric(_verify(files["shared_T"]), ["T"])["T"]
        state["KG"] = _vanraden_state(state["G"], False)
        state["KT"] = _stdlinear_state(state["T"], False, False)
    return state


dataset_state.cache_clear = _dataset_state_at.cache_clear


def _reference(dataset: str, role: str) -> dict:
    return _reference_at(str(REGISTRY_DIR), dataset, role)


@lru_cache(maxsize=2)
def _reference_at(registry: str, dataset: str, role: str) -> dict:
    return _numeric(_verify(datasets()[dataset]["files"][role]))


# ------------------------------------------------------------------ bundles
def load_bundle(card: dict) -> dict:
    """Arrays from the checksum-verified .npz, plus the canola .npz.json scalars; nested components split."""
    from .registry import verify_dependencies
    verify_dependencies(card)
    out, nested = {}, {}
    with np.load(resolve(card["bundle_path"]), allow_pickle=False) as data:
        for key in data.files:
            value = data[key]
            if value.dtype.kind in "US":
                continue
            if "__" in key:
                top, sub = key.split("__", 1)
                nested.setdefault(top, {})[sub] = value
            else:
                out[key] = value
    if card.get("bundle_meta_path"):
        scalars = json.loads(resolve(card["bundle_meta_path"]).read_text(encoding="utf-8"))["scalars"]
        for key, value in scalars.items():
            if isinstance(value, dict):
                nested.setdefault(key, {}).update(value)
            else:
                out[key] = value
    out.update(nested)
    return out


def _feature_state(X):
    x = np.asarray(X, float)
    mean = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    keep = sd > 1e-8
    return dict(mean=mean, scale=np.where(keep, sd, 1.0), keep=keep)


def _standardise(X, st, cols=None):
    if cols is None:
        cols = np.flatnonzero(st["keep"])
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
    x = np.asarray(X[:, cols], float)
    mu, sd = st["mean"][cols], st["scale"][cols]
    return (np.where(np.isfinite(x), x, mu) - mu) / sd, cols


def _block_energy(X) -> float:
    c = X - X.mean(axis=0)
    return float(np.mean(np.sum(c * c, axis=1)))


def _rbf(Xa, Xb, gamma):
    sq = np.sum(Xa * Xa, axis=1)[:, None] + np.sum(Xb * Xb, axis=1)[None, :] - 2.0 * (Xa @ Xb.T)
    return np.exp(-gamma * np.maximum(sq, 0.0))


def _dual_ridge(Xa, Xb, mask, y, frac):
    mean = Xa.mean(axis=0)
    a, b = Xa - mean, Xb - mean
    energy = np.mean(np.sum(a * a, axis=1))
    if not energy > 1e-12:
        raise ValueError("Training feature energy is degenerate.")
    a, b = a / np.sqrt(energy), b / np.sqrt(energy)
    a = a[mask]
    m = a.mean(axis=0)
    a, b = a - m, b - m
    if a.shape[1] < a.shape[0]:
        v, U = eigh(a.T @ a)
        project, cross = U.T @ a.T, b @ U
    else:
        v, U = eigh(a @ a.T)
        project, cross = U.T, (b @ a.T) @ U
    v = np.maximum(v, 0)
    ybar = float(np.mean(y))
    return ybar + cross @ ((project @ (y - ybar)) / (v + a.shape[0] * frac))


def _rows(value):
    return np.asarray(value, dtype=np.int64)


def _canola_family(fam, b, st, G, T, cache):
    if fam in ("LIN-G", "WK"):
        if "kg" not in cache:
            cache["kg"] = cached(("KG", st["name"]), G, lambda: _cross(st["KG"], G))
        K = cache["kg"]
        if fam == "WK":
            if "kt" not in cache:
                cache["kt"] = cached(("KT", st["name"]), T, lambda: _cross(st["KT"], T))
            w = float(b["w"])
            K = w * K + (1 - w) * cache["kt"]
        return float(b["beta0"]) + K[:, _rows(b["train_rows"])] @ np.asarray(b["alpha"], float).ravel()
    if fam == "LIN-T":
        rows = _rows(b["train_rows"])
        ya = np.asarray(b["y_train"], float)
        mask = np.isfinite(ya)
        fs = _feature_state(st["T"][rows])
        Xa, cols = _standardise(st["T"][rows], fs)
        Xb, _ = _standardise(T, fs, cols)
        return _dual_ridge(Xa, Xb, mask, ya[mask], float(b["frac"]))
    if fam == "ENET":
        rows = _rows(b["train_rows"])
        fg, ft = _feature_state(st["G"][rows]), _feature_state(st["T"][rows])
        Xa_g, cg = _standardise(st["G"][rows], fg)
        Xb_g, _ = _standardise(G, fg, cg)
        Xa_t, ct = _standardise(st["T"][rows], ft)
        Xb_t, _ = _standardise(T, ft, ct)
        if b.get("pca_dual_export") and "dual_G" in b and "dual_T" in b:
            # v1.1 export of the PCA-reduced ENET bundles: dual weights over the training lines, computed once with
            # the production eigendecomposition; no eigendecomposition here, so the prediction does not depend on
            # eigenvector signs (the v1.0 path below could differ by up to 0.39 with another eigensolver).
            return (Xb_g @ (Xa_g.T @ np.asarray(b["dual_G"], float)) + Xb_t @ (Xa_t.T @ np.asarray(b["dual_T"], float))
                    + float(b["intercept"]))
        if b.get("pca_reduced"):
            q = max(min(int(b.get("q_max") or 300), Xa_g.shape[0] - 10), 2)

            def pca(Xa, Xb):
                gram = Xa @ Xa.T
                d, U = np.linalg.eigh(0.5 * (gram + gram.T))
                order = np.argsort(d)[::-1][:q]
                s = np.sqrt(np.clip(d[order], 1e-12, None))
                U = U[:, order]
                return U * s[None, :], (Xb @ Xa.T) @ U / s[None, :]
            Xa_g, Xb_g = pca(Xa_g, Xb_g)
            Xa_t, Xb_t = pca(Xa_t, Xb_t)
        eg, et = _block_energy(Xa_g), _block_energy(Xa_t)
        sg = 1.0 / np.sqrt(eg if eg > 1e-12 else 1.0)
        s_t = 1.0 / np.sqrt(et if et > 1e-12 else 1.0)
        return np.concatenate([Xb_g * sg, Xb_t * s_t], axis=1) @ np.asarray(b["coef"], float) + float(b["intercept"])
    if fam == "KRR":
        cols = _rows(b["feature_cols"])
        mu, sd = np.asarray(b["feature_mean"], float), np.asarray(b["feature_scale"], float)
        tr = st["G"][np.ix_(_rows(b["train_rows_used"]), cols)]
        Xtr = (np.where(np.isfinite(tr), tr, mu) - mu) / sd
        Xev = (np.where(np.isfinite(G[:, cols]), G[:, cols], mu) - mu) / sd
        return _rbf(Xev, Xtr, float(b["gamma"])) @ np.asarray(b["dual_coef"], float) + float(b["mean_y"])
    raise ValueError("Unsupported model type: " + str(fam))


def _lingt_reference(dataset: str, st: dict) -> dict:
    """Shared reference of the re-exported Rice210 LIN-GT bundles (feature order, centring and
    scaling statistics); checked once against the state rebuilt from the pinned training matrix."""
    ref = _reference(dataset, "LINGT")
    if not st.get("lingt_checked"):
        kg = st["KG"]
        same = (np.array_equal(ref["G_cols"], kg["cols"]) and np.allclose(ref["G_mean"], kg["mu"], rtol=0, atol=1e-12)
                and np.allclose(ref["G_scale"], kg["sc"], rtol=0, atol=1e-12)
                and abs(float(ref["G_gower_scale"]) - kg["scale"]) <= 1e-12 * max(1.0, abs(kg["scale"]))
                and ref["G_ids"].shape == (st["G"].shape[1],) and ref["T_ids"].shape == (st["T"].shape[1],))
        if not same:
            raise ValueError("LIN-GT reference file is inconsistent with the training matrix; prediction stopped.")
        st["lingt_checked"] = True
    return ref


def _lingt_project(ref: dict, X) -> np.ndarray:
    """T features -> the centred, energy-scaled space the ridge dual weights were fitted in."""
    x = np.asarray(X, float)[:, _rows(ref["T_cols"])]
    z = (np.where(np.isfinite(x), x, ref["T_mean"]) - ref["T_mean"]) / ref["T_scale"]
    return (z - ref["T_center"]) / np.sqrt(float(ref["T_energy"])) - ref["T_center2"]


def _rice_lingt(b, st, G, T, dataset):
    """Re-exported Rice210 LIN-GT bundle: GBLUP dual weights (G) and ridge dual weights (T) with
    the stored stack weights. Returns (prediction, G component, T component)."""
    cg, ct = b.get("component_G"), b.get("component_T")
    if not isinstance(cg, dict) or not isinstance(ct, dict):
        raise ValueError("This model file only stores combined weights; predictions cannot be recomputed from it. A re-exported model package is required.")
    ref = _lingt_reference(dataset, st)
    g_rows, t_rows = _rows(cg["final_train_rows"]), _rows(ct["final_train_rows"])
    alpha, dual = np.asarray(cg["alpha"], float), np.asarray(ct["dual"], float)
    if alpha.shape != g_rows.shape or dual.shape != t_rows.shape:
        raise ValueError("The dual weights in the LIN-GT model package are inconsistent with the number of training lines.")
    pg = float(cg["beta0"]) + cached(("KG", dataset), G, lambda: _cross(st["KG"], G))[:, g_rows] @ alpha
    if "lingt_a" not in st:
        st["lingt_a"] = _lingt_project(ref, st["T"])
    pt = float(ct["y_mean"]) + (_lingt_project(ref, T) @ st["lingt_a"][t_rows].T) @ dual
    return float(b["b0"]) + float(b["wT"]) * pt + float(b["wG"]) * pg, pg, pt


def model_feature_ids(dataset: str):
    """{layer: identifiers in model order} for datasets that registered a feature-ID reference; else None."""
    d = datasets().get(dataset, {})
    role = d.get("feature_id_reference")
    if not role or role not in d.get("files", {}):
        return None
    ref = _reference(dataset, role)
    return {layer: ref[f"{layer}_ids"] for layer in ("G", "T") if f"{layer}_ids" in ref}


def check_feature_ids(dataset: str, supplied: dict) -> dict:
    """Compare supplied feature identifiers with the model order. A wrong order or a wrong
    identifier is refused (ValueError); layers the dataset holds no identifiers for stay unverified."""
    known = model_feature_ids(dataset) or {}
    verified = {}
    for layer, ids in supplied.items():
        if ids is None:
            continue
        if layer not in known:
            verified[layer] = False
            continue
        got = np.asarray(ids).astype(str).reshape(-1)
        want = np.asarray(known[layer]).astype(str)
        if got.shape != want.shape:
            raise ValueError(f"{layer} feature index count ({len(got)}) does not match the model's feature count ({len(want)}).")
        wrong = np.flatnonzero(got != want)
        if len(wrong):
            first = int(wrong[0])
            kind = "order" if set(got.tolist()) == set(want.tolist()) else "index"
            raise ValueError(f"{layer} feature {kind} does not match the model: {len(wrong)} column(s) differ in total; column {first + 1} should be "
                             f"{want[first]}, but the input is {got[first]}. Please reorder features to match the model's feature order before predicting.")
        verified[layer] = True
    return verified


def _rice_family(fam, b, st, G, T, dataset):
    if fam == "LIN-GT":
        return _rice_lingt(b, st, G, T, dataset)[0]
    if fam in ("LIN-G", "WK"):
        K = cached(("KG", dataset), G, lambda: _cross(st["KG"], G))
        if fam == "WK":
            w = float(b["w"])
            K = w * K + (1 - w) * cached(("KT", dataset), T, lambda: _cross(st["KT"], T))
        return float(b["beta0"]) + K[:, _rows(b["final_train_rows"])] @ np.asarray(b["alpha"], float)
    if fam == "ENET":
        ref = _reference(dataset, "ENET")

        def standardised_g():
            xg = np.asarray(G, float)[:, _rows(ref["G_cols"])]
            return (np.where(np.isfinite(xg), xg, ref["G_mean"]) - ref["G_mean"]) / ref["G_scale"]
        X = cached(("ENET_G", dataset), G, standardised_g)
        if "T_cols" in ref:
            xt = np.asarray(T, float)[:, _rows(ref["T_cols"])]
            Xt = (np.where(np.isfinite(xt), xt, ref["T_mean"]) - ref["T_mean"]) / ref["T_scale"]
            X = np.concatenate([X * float(ref["G_block_rescale"]), Xt * float(ref["T_block_rescale"])], axis=1)
        return float(b["intercept"]) + X @ np.asarray(b["coef"], float)
    if fam == "KRR":
        ref = _reference(dataset, "KRR")

        def squared_distances():
            xb = np.asarray(G, float)[:, _rows(ref["final_cols"])]
            Xb = (np.where(np.isfinite(xb), xb, ref["final_mean"]) - ref["final_mean"]) / ref["final_scale"]
            Xtr = np.asarray(ref["G_train_std"], float)
            return np.sum(Xb * Xb, axis=1)[:, None] + np.sum(Xtr * Xtr, axis=1)[None, :] - 2.0 * (Xb @ Xtr.T)
        sq = cached(("KRR_sq", dataset), G, squared_distances)       # the same arithmetic as _rbf()
        return np.exp(-float(b["gamma"]) * np.maximum(sq, 0.0)) @ np.asarray(b["dual_coef"], float) + float(b["y_train_mean"])
    raise ValueError("Unsupported model type: " + str(fam))


def predict_arrays(card: dict, T=None, G=None, mode=None, feature_ids=None) -> dict:
    """G / T: samples x model features in model order (raw dosage 0/1/2; expression on the card's scale).

    feature_ids: optional {"G": ids, "T": ids} of the supplied columns; when the dataset has a
    registered identifier list, a wrong order or wrong identifier is refused."""
    if not card.get("deployable", True):
        raise ValueError(card.get("undeployable_reason", "This model package is incomplete and cannot be used for prediction."))
    if feature_ids:
        check_feature_ids(card["dataset"], {k: v for k, v in feature_ids.items() if k in card["input_layers"]})
    layers = list(card["input_layers"])
    expected = "T" if layers == ["T"] else "G+T" if "T" in layers else "G"
    if mode is not None and mode != expected:
        raise ValueError(f"This model can only use the {expected} input mode.")
    d = datasets()[card["dataset"]]
    arrays = {}
    for layer, value in (("G", G), ("T", T)):
        if layer not in layers:
            continue
        if value is None:
            raise ValueError(f"Missing required {layer} input for the model.")
        array = np.asarray(value, float)
        if array.ndim != 2 or not len(array) or array.shape[1] != int(d["n_features"][layer]):
            raise ValueError(f"{layer} must provide all {d['n_features'][layer]} features in model order.")
        if np.isinf(array).any():
            raise ValueError(f"{layer} input contains infinite values.")
        if layer == "G":
            valid = array[np.isfinite(array)]
            if len(valid) and (valid.min() < 0 or valid.max() > 2):
                raise ValueError("G must be 0/1/2 dosage or a missing value.")
        arrays[layer] = array
    if len({len(a) for a in arrays.values()}) != 1:
        raise ValueError("T and G have inconsistent sample counts.")
    if card.get("no_predictive_signal"):
        # Not predictable (random-split cross-validated R2 <= 0, the card's signal_check): the tool says so and
        # returns the training mean (models that also predict a constant are noted in the card's message).
        mean = float(card["no_predictive_signal_detail"]["training_mean"])
        pred = np.full(len(next(iter(arrays.values()))), mean)
        return dict(prediction=pred, components=pred[:, None], component_names=["training_mean"], mode=expected,
                    deployable=True, no_predictive_signal=True, flag=NO_SIGNAL_FLAG,
                    message=(card.get("no_predictive_signal_detail") or {}).get("message") or NO_SIGNAL_ZH)
    if d["kind"] == "trained":
        return _predict_trained(card, arrays.get("G"), arrays.get("T"), expected)
    from threadpoolctl import threadpool_limits
    bundle = load_bundle(card)
    state = dataset_state(card["dataset"])
    fam = card["selected_family"]
    g, t = arrays.get("G"), arrays.get("T")
    with threadpool_limits(limits=1):
        if d["kind"] == "rice" and fam == "LIN-GT":
            pred, pg, pt = _rice_lingt(bundle, state, g, t, card["dataset"])
            components, names = np.column_stack([pg, pt]), ["LIN-G", "LIN-T"]
        elif d["kind"] == "rice":
            pred = _rice_family(fam, bundle, state, g, t, card["dataset"])
            components, names = pred[:, None], [fam]
        elif fam in ("LIN-GT", "BLEND"):
            cache = {}
            pg = _canola_family("LIN-G", bundle["component_G"], state, g, t, cache)
            pt = _canola_family("LIN-T", bundle["component_T"], state, g, t, cache)
            if fam == "LIN-GT":
                pred = float(bundle["b0"]) + float(bundle["w1"]) * pg + float(bundle["w2"]) * pt
            else:
                pred = float(bundle["w"]) * pg + (1 - float(bundle["w"])) * pt
            components, names = np.column_stack([pg, pt]), ["LIN-G", "LIN-T"]
        else:
            pred = _canola_family(fam, bundle, state, g, t, {})
            components, names = pred[:, None], [fam]
    return dict(prediction=np.asarray(pred, float), components=components, component_names=names,
                mode=expected, deployable=True, no_predictive_signal=False)


def _predict_trained(card, G, T, mode):
    """A model written by cropmetacast train, recomputed from its files (train.bundle.predict_card)."""
    from .config import MODELS_DIR
    from .train.bundle import predict_card
    res = predict_card(Path(MODELS_DIR), card, G=G, T=T, with_reliability=False)
    pred = np.asarray(res["prediction_model"], float)
    return dict(prediction=pred, components=pred[:, None], component_names=[card["selected_family"]], mode=mode,
                deployable=True, no_predictive_signal=False)


# ------------------------------------------------------------------ inputs
_META_KEYS = ("dataset", "species", "tissue", "t_platform", "g_platform", "g_source")


def _read_npz(path) -> dict:
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("check, predict --model and predict-all take rice and canola inputs as NPZ files in model feature order; cropmetacast predict --species reads VCF, BCF, PLINK, HapMap and tables and matches them by position or identifier.")
    try:
        data = _numeric(path)
    except ValueError as exc:
        raise ValueError("NPZ contains object arrays; refusing to read. Please save as fixed-length strings or numeric arrays instead.") from exc
    out = {}
    for key, value in data.items():
        out[key] = str(value.reshape(-1)[0]) if key in _META_KEYS and value.size == 1 else value
    return out


def _signatures() -> dict:
    table = {}
    for name, d in datasets().items():
        for layer, count in d["n_features"].items():
            table.setdefault((layer, int(count)), []).append(name)
    return table


def recognize_input(path):
    """Identify an NPZ aligned to a rice or canola model by its layer / feature-count signature. None if not one."""
    path = Path(path)
    if path.suffix.lower() != ".npz" or not datasets():
        return None
    try:
        data = _read_npz(path)
    except (ValueError, OSError):
        return None
    table, layers, candidates = _signatures(), {}, None
    for layer in ("G", "T"):
        value = data.get(layer)
        if isinstance(value, np.ndarray) and value.ndim == 2 and (layer, value.shape[1]) in table:
            layers[layer] = value.shape
            names = set(table[(layer, value.shape[1])])
            candidates = names if candidates is None else candidates & names
    if not layers:
        return None
    declared = data.get("dataset")
    if isinstance(declared, str) and declared in datasets():
        candidates = (candidates or set()) & {declared}
    candidates = sorted(candidates or [])
    if not candidates:
        return dict(status="REFUSE", recognized=False, layers=sorted(layers),
                    reasons=["The feature counts of G and T do not belong to the same dataset of the model repository, or do not match the declared dataset."])
    d = datasets()[candidates[0]]
    g_source = data.get("g_source") if isinstance(data.get("g_source"), str) else None
    if "G" in layers and d.get("g_source_required"):
        g_type = "rnaseq_snp_calls" if g_source == d["g_source_required"] else "genotype_source_undeclared"
    else:
        g_type = "genotype_dosage" if "G" in layers else None
    input_type = "+".join(f"{d['platform'][layer]}" for layer in sorted(layers))
    species = {datasets()[c]["species"] for c in candidates}
    return dict(status="OK", recognized=True, input_type=input_type, layers=sorted(layers),
                species=species.pop() if len(species) == 1 else "unknown",
                dataset=candidates[0] if len(candidates) == 1 else None, dataset_candidates=candidates,
                n_samples=int(next(iter(layers.values()))[0]),
                n_features={k: int(v[1]) for k, v in layers.items()},
                genotype_source=g_type, id_verified=False,
                reasons=["Identified by layer and feature count; the data preparation for this dataset did not retain feature indices, so indices cannot be checked individually."] +
                           (["Multiple datasets share this feature set; please declare the dataset or tissue."] if len(candidates) > 1 else []))


def _coverage(matrix, present):
    if present is not None:
        present = np.asarray(present)
        if present.dtype.kind != "b" or present.shape != (matrix.shape[1],):
            raise ValueError("Feature presence mask does not match the number of matrix columns.")
        return float(present.mean())
    return float(np.isfinite(matrix).any(axis=0).mean())


def prepare_input(path, card: dict, genotype_path=None, tissue=None, species=None, **_ignored) -> dict:
    data = _read_npz(path)
    if genotype_path is not None:
        extra = _read_npz(genotype_path)
        for key in ("G", "g_present", "g_platform", "g_source", "g_ids"):
            if key in extra:
                data[key] = extra[key]
    d = datasets()[card["dataset"]]
    prepared = dict(warnings=[], conversion_metadata=dict(input_contract="production_aligned_npz", id_verified=False))
    # Optional g_ids / t_ids: refused when they differ from the model order (datasets with a registered list).
    supplied = {layer: data.get(f"{layer.lower()}_ids") for layer in card["input_layers"]}
    checked = check_feature_ids(card["dataset"], supplied)
    used = [layer for layer in card["input_layers"] if data.get(layer) is not None]
    prepared["conversion_metadata"].update(
        id_verified=bool(used) and all(checked.get(layer) is True for layer in used),
        feature_ids_verified=sorted(k for k, v in checked.items() if v))
    n = None
    for layer in ("G", "T"):
        value = data.get(layer)
        if value is None:
            continue
        matrix = np.asarray(value, float)
        if matrix.ndim != 2 or matrix.shape[1] != int(d["n_features"].get(layer, -1)):
            raise ValueError(f"{layer} feature count does not match the feature set of model {card['dataset']}; cannot align.")
        prepared[layer] = matrix
        prepared[f"coverage_{layer.lower()}"] = _coverage(matrix, data.get(f"{layer.lower()}_present"))
        n = len(matrix) if n is None else n
    samples = data.get("samples")
    prepared["samples"] = [str(x) for x in samples] if samples is not None else [f"sample_{i + 1}" for i in range(n or 0)]
    declared_tissue = tissue if tissue is not None else data.get("tissue")
    prepared.update(species=species if species is not None else data.get("species"),
                    tissue=declared_tissue, tissue_explicit=isinstance(declared_tissue, str) and bool(declared_tissue.strip()),
                    t_platform=data.get("t_platform"), g_platform=data.get("g_platform"), g_source=data.get("g_source"))
    return prepared


# ------------------------------------------------------------------ input checks
def _fallback(card: dict):
    for entry in card.get("fallbacks", []):
        try:
            candidate = get_card(entry["model_id"])
        except KeyError:
            continue
        if candidate.get("is_fallback") and candidate["input_layers"] == ["G"] and candidate.get("deployable", True):
            return dict(model_id=candidate["id"], model_label=candidate["model_label"],
                        metrics=candidate.get("cv_metrics", {}), limitations=candidate["limitations"],
                        requires_explicit_selection=True)
    return None


def check_prepared(prepared: dict, card: dict) -> dict:
    """Input checks of the rice and canola final models; never predicts and never switches model on its own."""
    decisions, statistics = [], {}
    warnings = list(dict.fromkeys(str(x) for x in prepared.get("warnings", [])))

    def add(status, reason, code):
        decisions.append(dict(status=status, code=code, reason=reason))
        if status == "WARN" and reason not in warnings:
            warnings.append(reason)

    d = datasets()[card["dataset"]]
    thresholds = card["applicability_thresholds"]
    layers = list(card["input_layers"])
    if not card.get("deployable", True):
        add("REFUSE", card.get("undeployable_reason", "This model package is incomplete and cannot be used for prediction."), "model_not_deployable")
    species = species_key(prepared.get("species"))
    trained = d.get("kind") == "trained"
    if trained and species_key(d.get("species")) == "unknown":
        pass                     # trained without a species: nothing to check against
    elif species == "unknown":
        add("WARN", f"Cannot confirm input species; this model only applies to {d['species_label']}.", "species_unconfirmed")
    elif species != species_key(d["species"]):
        add("REFUSE", f"Input species does not match the model; this model only applies to {d['species_label']} and cannot predict across species.", "species_mismatch")
    tissue = tissue_key(prepared.get("tissue"))
    explicit = bool(prepared.get("tissue_explicit")) and tissue != "unknown"
    t_refused = False
    if trained and tissue_key(d.get("tissue")) == "unknown":
        pass                     # trained without a tissue: nothing to check against
    elif explicit and tissue_key(tissue) != tissue_key(d["tissue"]):
        add("REFUSE", f"Declared tissue does not match the model's training tissue ({d['tissue_label']}).", "tissue_mismatch")
        t_refused = "T" in layers
    elif not explicit and "T" in layers:
        add("REFUSE", f"Models using transcriptome data require the tissue to be explicitly declared as {d['tissue_label']}; it cannot be used if undeclared.", "tissue_undeclared_T")
        t_refused = True
    elif not explicit:
        add("WARN", f"Tissue not declared; predictions correspond to the model's training tissue ({d['tissue_label']}).", "tissue_unconfirmed")
    counts = set()
    g_ok = prepared.get("G") is not None
    for layer in layers:
        matrix = prepared.get(layer)
        if matrix is None:
            add("REFUSE", f"Missing required {layer} input for the model.", f"missing_{layer}")
            t_refused |= layer == "T"
            continue
        matrix = np.asarray(matrix)
        counts.add(len(matrix))
        coverage = prepared.get(f"coverage_{layer.lower()}")
        try:
            coverage = float(coverage)
        except (TypeError, ValueError):
            coverage = float("nan")
        low = float(thresholds[f"{layer}_coverage_refuse_below"])
        high = float(thresholds[f"{layer}_coverage_warn_below"])
        label = "Model gene coverage" if layer == "T" else "Genotype marker match rate"
        if not np.isfinite(coverage) or not 0 <= coverage <= 1:
            status, reason = "REFUSE", f"Unable to verify {layer} feature match rate."
        else:
            status = "REFUSE" if coverage < low else "WARN" if coverage < high else "OK"
            reason = f"{label} {100 * coverage:.2f}%; below {100 * low:.0f}% rejects, below {100 * high:.0f}% warns."
            statistics[layer] = dict(coverage_percent=round(100 * coverage, 2), coverage_unit="%",
                                     missing_value_count=int(matrix.size - np.isfinite(matrix).sum()))
        add(status, reason, f"coverage_{layer}")
        t_refused |= layer == "T" and status == "REFUSE"
        g_ok &= not (layer == "G" and status == "REFUSE")
        platform = prepared.get(f"{layer.lower()}_platform")
        if trained:
            pass                 # trained models: features matched by identifier (coverage above)
        elif layer == "T" and platform != d["platform"]["T"]:
            add("REFUSE", f"Transcriptome platform or ID system is inconsistent with the model (model requires {d['platform']['T']}); cannot use the transcriptome-containing model.", "platform_mismatch_T")
            t_refused = True
        elif layer == "G" and platform not in (None, d["platform"]["G"]):
            add("REFUSE", f"Genotype marker set is inconsistent with the model (model requires {d['platform']['G']}).", "platform_mismatch_G")
            g_ok = False
    if "G" in layers and d.get("g_source_required") and prepared.get("G") is not None \
            and prepared.get("g_source") != d["g_source_required"]:
        add("REFUSE", "The genotypes of this population are derived from RNA-seq variant calling; new samples must provide RNA-seq genotypes on the same locus set - array or resequencing genotypes are not accepted.", "g_source_not_rnaseq")
        g_ok = False
    samples = prepared.get("samples")
    if samples is not None:
        counts.add(len(samples))
    if len(counts) > 1:
        add("REFUSE", "Input layers or sample IDs have inconsistent sample counts.", "sample_count_mismatch")
    result_extra = {}
    if (t_refused or not card.get("deployable", True)) and "T" in layers:
        fallback = _fallback(card) if (g_ok and prepared.get("G") is not None) else None
        if fallback is not None:
            result_extra["recommended_fallback"] = fallback
            add("WARN", "This model needs the transcriptome, which cannot be used for this input; as a genotype is provided, the genotype-only backup model named in recommended_fallback can be selected explicitly (cropmetacast predict --species selects it automatically).", "fallback_available_G")
        else:
            result_extra["fallback_unavailable_reason"] = (
                "No usable genotype provided, so the genotype-only backup model cannot be used." if not (g_ok and prepared.get("G") is not None)
                else card.get("fallback_unavailable_reason", "This metabolite has no genotype-only backup model."))
    if card.get("is_fallback"):
        add("WARN", "Genotype-only backup model (used when no transcriptome is provided); the accuracy and interval on its "
                    "card are its own cross-validated values.", "genotype_only_fallback")
    if card.get("no_predictive_signal"):
        add("WARN", (card.get("no_predictive_signal_detail") or {}).get("message") or NO_SIGNAL_ZH, "no_predictive_signal")
        result_extra.update(no_predictive_signal=True, prediction_flag=NO_SIGNAL_FLAG)
    if not any(x["status"] == "REFUSE" for x in decisions) and "G" in layers:
        relation = line_relatedness(card["dataset"], prepared["G"])
        threshold = float(d["relatedness_loo_q05"])
        outside = int((relation < threshold).sum())
        statistics.setdefault("G", {})["relatedness"] = dict(
            minimum=round(float(relation.min()), 6), maximum=round(float(relation.max()), 6),
            loo_q05=round(threshold, 6), outside_count=outside)
        if outside:
            add("WARN", f"{outside} samples have a maximum relatedness to training lines below the 5th percentile of the training lines' leave-one-out maximum, placing them outside the training population.", "outside_training_population")
    status = max((x["status"] for x in decisions), key=_RANK.get, default="OK")
    if status == "OK":
        add("OK", "Species, tissue, platform and feature coverage checks passed; the model still applies only within the range recorded on its model card.", "passed")
    return dict(model_id=card["id"], status=status, reasons=[x["reason"] for x in decisions],
                warnings=warnings, decisions=decisions, statistics=statistics, **result_extra)


def line_relatedness(dataset: str, G) -> np.ndarray:
    """Largest genomic relationship of each line to the training lines (the relatedness check)."""
    return cached(("KG", dataset), G, lambda: _cross(dataset_state(dataset)["KG"], G)).max(axis=1)


# ------------------------------------------------------------------ entry-point routing
def card_species(card) -> str:
    """Species key of a card; maize cards written before the species field default to maize."""
    return species_key(card.get("species_key") or card.get("species") or "maize")


def install():
    """Route the rice and canola cards (bundle type production) through the registry / predictor entry points.

    Their public functions are wrapped here; an earlier development build changed registry.py and predictor.py
    only for the kernel_fe bundles of the maize kernel fatty-acid ratio models.
    Maize ids and maize cards go straight to the original functions.
    """
    import functools
    from . import predictor, registry
    if getattr(registry, "_production_installed", False):
        return
    maize_get, maize_list, maize_load, maize_predict = (registry.get_card, registry.list_cards,
                                                        registry.load_bundle, predictor.predict_arrays)

    @functools.wraps(maize_get)
    def get_card_any(model_id):
        if model_id in _index("trained"):            # kind "trained": cards written by cropmetacast train
            return get_card(model_id)
        if any(model_id in _index(species) for species in SPECIES_INDEX):
            return get_card(model_id)
        return maize_get(model_id)

    @functools.wraps(maize_list)
    def list_cards_any(species=None):
        if species == "trained":
            return list_cards("trained")
        return maize_list() if species in (None, "maize") else list_cards(species)

    @functools.wraps(maize_load)
    def load_bundle_any(card_or_id):
        card = get_card_any(card_or_id) if isinstance(card_or_id, str) else card_or_id
        if is_trained(card):
            from .config import MODELS_DIR
            from .train.bundle import load_trained_bundle
            return load_trained_bundle(Path(MODELS_DIR), card)
        return load_bundle(card) if is_production(card) else maize_load(card_or_id)

    @functools.wraps(maize_predict)
    def predict_arrays_any(card_or_id, T=None, G=None, mode="G+T", feature_ids=None):
        card = get_card_any(card_or_id) if isinstance(card_or_id, str) else card_or_id
        if is_trained(card):                          # kind "trained": train.bundle.predict_card
            return predict_arrays(card, T=T, G=G, mode=mode)
        if is_production(card):
            return predict_arrays(card, T=T, G=G, mode=mode, feature_ids=feature_ids)
        return maize_predict(card_or_id, T=T, G=G, mode=mode)

    registry.get_card, registry.list_cards, registry.load_bundle = get_card_any, list_cards_any, load_bundle_any
    registry.card_species = card_species
    predictor.predict_arrays = predict_arrays_any
    registry._production_installed = True


install()
