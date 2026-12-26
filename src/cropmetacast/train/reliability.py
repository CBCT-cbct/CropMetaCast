"""Per-line reliability of predictions.

GBLUP-type models (LIN-G; WK with its weighted kernel). With y = 1 mu + g + e, g ~ N(0, sg K),
e ~ N(0, sg delta I) and mu estimated by GLS, the prediction error variance of the genetic value of a
line i that is not among the training lines t is

    PEV_i = sg * (K_ii - k_i' P k_i),   P = C - C 1 (1' C 1)^-1 1' C,   C = (K_tt + delta I)^-1,

where k_i holds the relationships of line i with the training lines (the C22 block of Henderson's
mixed-model equations, extended to an unobserved line). The reliability is

    rel_i = 1 - PEV_i / (sg K_ii) = k_i' P k_i / K_ii,

the squared correlation between the predicted and the true genetic value. It needs only K and
delta = se / sg (h2 = mean diag(K) / (mean diag(K) + delta) on the scale of the relationship matrix);
sg cancels. For the mean over lines, E[r2(y, g_hat)] ~ h2 * mean(rel).

Other model types (LIN-T, LIN-GT, BLEND, ENET, KRR) have no closed-form PEV. For them two things are
reported: (1) the reliability of the GBLUP model of the same metabolite on the same training lines
(labelled "GBLUP proxy"; its delta is the REML estimate of the metabolite), and (2) relatedness
indices that do not depend on any model: the largest relationship of the line with a training line
(raw relationship-matrix value, as used by the applicability check), the largest and the mean
genomic correlation K_ij / sqrt(K_ii K_jj) over the training lines, and the mean over the five most
related training lines. A line is flagged as outside the training population when its largest
relationship is below the 5th percentile of the training lines' leave-one-out maxima.
"""
from __future__ import annotations

import numpy as np


class PEVEngine:
    """Eigendecomposition of the training relationship matrix, shared by every delta (metabolite)."""

    def __init__(self, K_tt):
        K_tt = np.asarray(K_tt, float)
        d, U = np.linalg.eigh(0.5 * (K_tt + K_tt.T))
        self.d = np.clip(d, 0.0, None)
        self.U = U
        self.it = U.sum(axis=0)          # U' 1
        self.n = len(K_tt)

    def project(self, K_xt):
        """A = K_xt U (n_new x n_train); computed once per set of new lines."""
        return np.asarray(K_xt, float) @ self.U

    def kPk(self, A, delta):
        w = 1.0 / (self.d + float(delta))
        kCk = (A * A) @ w
        oneCk = A @ (w * self.it)
        oneC1 = float(np.sum(w * self.it * self.it))
        return kCk - oneCk * oneCk / oneC1

    def reliability(self, A, K_xx_diag, delta):
        rel = self.kPk(A, delta) / np.asarray(K_xx_diag, float)
        return np.clip(rel, 0.0, 1.0)


def gblup_reliability(K_tt, K_xt, K_xx_diag, delta):
    """rel_i = 1 - PEV_i / (sg K_ii) for new lines x (rows of K_xt) given training lines t."""
    eng = PEVEngine(K_tt)
    return eng.reliability(eng.project(K_xt), K_xx_diag, delta)


def pev_ratio(K_tt, K_xt, K_xx_diag, delta):
    """PEV_i / sg (prediction error variance in units of the genetic variance parameter)."""
    eng = PEVEngine(K_tt)
    return np.asarray(K_xx_diag, float) - eng.kPk(eng.project(K_xt), delta)


def delta_from_h2(h2, mean_diag):
    """delta = se/sg from h2 on the scale of the relationship matrix (h2 = sg md / (sg md + se))."""
    h2 = float(np.clip(h2, 1e-6, 1 - 1e-6))
    return float(mean_diag) * (1.0 - h2) / h2


def loo_max_relationship(K_tt):
    """Largest relationship of each training line with any other training line."""
    K = np.array(K_tt, float, copy=True)
    np.fill_diagonal(K, -np.inf)
    return K.max(axis=1)


def relatedness_indices(K_xt, K_xx_diag, K_tt_diag, loo_q05=None, top=5):
    """Model-independent relatedness of new lines to the training lines.

    max_relationship: largest raw relationship-matrix value with a training line (applicability check);
    max_correlation, mean_top5_correlation, mean_correlation: genomic correlations K_ij / sqrt(K_ii K_jj);
    outside_training_population: max_relationship below the 5th percentile of the training LOO maxima."""
    K_xt = np.asarray(K_xt, float)
    sx = np.sqrt(np.clip(np.asarray(K_xx_diag, float), 1e-12, None))
    st = np.sqrt(np.clip(np.asarray(K_tt_diag, float), 1e-12, None))
    corr = K_xt / sx[:, None] / st[None, :]
    k = min(top, corr.shape[1])
    top_k = -np.sort(-corr, axis=1)[:, :k]
    out = dict(max_relationship=K_xt.max(axis=1), max_correlation=corr.max(axis=1),
               mean_top5_correlation=top_k.mean(axis=1), mean_correlation=corr.mean(axis=1))
    if loo_q05 is not None:
        out["outside_training_population"] = out["max_relationship"] < float(loo_q05)
    return out


# ------------------------------------------------------------------------------------------ release models
def _self_diag(state, new):
    """Diagonal of the relationship matrix of new lines, on the scale of a multispecies kernel state."""
    new = np.asarray(new, float)
    if state["kind"] == "vanraden":
        Zn = np.where(np.isfinite(new), new, state["fill"]) - state["shift"]
        d = np.einsum("ij,ij->i", Zn, Zn) / state["denom"]
    else:
        x = new[:, state["cols"]]
        Zn = (np.where(np.isfinite(x), x, state["mu"]) - state["mu"]) / state["sc"]
        d = np.einsum("ij,ij->i", Zn, Zn) / state["Z"].shape[1]
    return d / state["scale"] if state["scale"] != 1.0 else d


class _Context:
    """Quantities shared by every model of one released dataset for one set of new lines: the cross-kernels of the
    new lines with the training lines, eigendecompositions of training-kernel submatrices (one per set of training
    rows) and the training values used for the GBLUP proxy. The arithmetic per model is that of a single call."""

    def __init__(self, dataset, G, T=None):
        from .. import multispecies as ms
        self.dataset = dataset
        self.d = ms.datasets()[dataset]
        self.st = ms.dataset_state(dataset)
        self.G = np.asarray(G, float)
        self.KG_x = ms._cross(self.st["KG"], self.G)
        self.KG_xx = _self_diag(self.st["KG"], self.G)
        self.K_all = self.st["KG"]["K"]
        self.T = None if T is None else np.asarray(T, float)
        self.t_present = None if self.T is None else np.isfinite(self.T).any(axis=1)
        self._kt = None
        self._engines, self._projections, self._reml, self._y = {}, {}, {}, None

    def kt(self):
        from .. import multispecies as ms
        if self._kt is None:
            if self.T is None or "KT" not in self.st:
                raise ValueError("The weighted-kernel model needs expression data.")
            self._kt = (ms._cross(self.st["KT"], self.T), _self_diag(self.st["KT"], self.T))
        return self._kt

    def reliability(self, key, K_tt, K_xt, K_xx, delta):
        """PEV reliability with the eigendecomposition of K_tt cached under `key` (same rows, same kernel)."""
        if key not in self._engines:
            self._engines[key] = PEVEngine(K_tt)
            self._projections[key] = self._engines[key].project(K_xt)
        return self._engines[key].reliability(self._projections[key], K_xx, delta)

    def training_values(self):
        """Targets and training values of a rice dataset (hash-pinned training matrix of the models record; its
        identifier arrays are object arrays, so the file is opened with pickle only after its SHA-256 has been
        checked against the pin in datasets.json)."""
        from .. import multispecies as ms
        if self._y is None:
            path = ms._verify(self.d["files"]["data"])
            with np.load(path, allow_pickle=True) as z:
                self._y = ([str(t) for t in z["targets"]], np.asarray(z["Y"], float))
        return self._y

    def proxy_delta(self, card):
        """REML delta of the card's metabolite on its training lines (GBLUP proxy)."""
        from . import _production as rl
        targets, Y = self.training_values()
        y = Y[:, targets.index(str(card["target"]))]
        rows = np.flatnonzero(np.isfinite(y))
        key = rows.tobytes()
        if key not in self._reml:
            self._reml[key] = rl.REMLEigen(self.K_all[np.ix_(rows, rows)])
        return float(self._reml[key].fit(y[rows])["delta"]), rows


def _rice_proxy_delta(card, K_all):
    """REML delta of the card's metabolite on the training lines of a rice dataset (GBLUP proxy)."""
    from .. import multispecies as ms
    from . import _production as rl
    path = ms._verify(ms.datasets()[card["dataset"]]["files"]["data"])
    with np.load(path, allow_pickle=True) as z:
        targets = [str(t) for t in z["targets"]]
        Y = np.asarray(z["Y"], float)
    j = targets.index(str(card["target"]))
    y = Y[:, j]
    rows = np.flatnonzero(np.isfinite(y))
    return float(rl.REMLEigen(K_all[np.ix_(rows, rows)]).fit(y[rows])["delta"]), rows


def _card_reliability(card, ctx, proxy_delta="auto"):
    """Reliability of one released rice or canola model for the lines of `ctx` (see reliability_for_card)."""
    from .. import multispecies as ms
    d = ctx.d
    bundle = ms.load_bundle(card)
    fam = card["selected_family"]
    K_all = ctx.K_all
    out = dict(model_id=card["id"], family=fam)
    comp = None
    if fam in ("LIN-G", "WK"):
        comp = bundle
    elif fam in ("LIN-GT", "BLEND") and isinstance(bundle.get("component_G"), dict):
        comp = bundle["component_G"]
    rows_key = "final_train_rows" if d["kind"] == "rice" else "train_rows"
    delta = None
    if comp is not None and rows_key in comp:
        rows = np.asarray(comp[rows_key], np.int64)
        if "delta" in comp:
            delta = float(comp["delta"])
        elif isinstance(bundle.get("component_T"), dict) and "y_train" in bundle["component_T"]:
            # canola LIN-GT/BLEND: the GBLUP component stores alpha = (K + delta I)^-1 (y - beta0) but not delta;
            # with the training values of the T component, delta = <alpha, y - beta0 - K alpha> / <alpha, alpha>.
            ct = bundle["component_T"]
            yv = dict(zip(np.asarray(ct["train_rows"], np.int64).tolist(), np.asarray(ct["y_train"], float).tolist()))
            if all(int(r) in yv for r in rows):
                a = np.asarray(comp["alpha"], float).ravel()
                y = np.asarray([yv[int(r)] for r in rows])
                resid = y - float(comp["beta0"]) - K_all[np.ix_(rows, rows)] @ a
                if float(a @ a) > 0:
                    delta = max(float(a @ resid) / float(a @ a), 0.0)
                    out["delta_recovery_residual"] = float(np.max(np.abs(resid - delta * a)) / (np.std(y) or 1.0))
    if delta is not None:
        if fam == "WK":
            w = float(bundle["w"])
            KT_x, KT_xx = ctx.kt()
            KT_all = ctx.st["KT"]["K"]
            rel = ctx.reliability(
                ("WK", w, rows.tobytes()), w * K_all[np.ix_(rows, rows)] + (1 - w) * KT_all[np.ix_(rows, rows)],
                w * ctx.KG_x[:, rows] + (1 - w) * KT_x[:, rows], w * ctx.KG_xx + (1 - w) * KT_xx, delta)
            out["reliability"] = np.where(ctx.t_present, rel, np.nan)     # lines without expression: model not used
        else:
            out["reliability"] = ctx.reliability(("G", rows.tobytes()), K_all[np.ix_(rows, rows)], ctx.KG_x[:, rows],
                                                 ctx.KG_xx, delta)
        out["reliability_basis"] = "exact (model kernel)" if fam in ("LIN-G", "WK") else "GBLUP component of the model"
    elif proxy_delta is not None and not (proxy_delta == "auto" and d["kind"] != "rice"):
        if proxy_delta == "auto":
            delta, rows = ctx.proxy_delta(card)
        else:
            delta, rows = float(proxy_delta), np.arange(len(K_all))
        out["reliability"] = ctx.reliability(("G", rows.tobytes()), K_all[np.ix_(rows, rows)], ctx.KG_x[:, rows],
                                             ctx.KG_xx, delta)
        out["reliability_basis"] = "GBLUP proxy"
        out["proxy_delta"] = delta
    else:
        out["reliability"] = None
        out["reliability_basis"] = "not available (no GBLUP component; pass proxy_delta)"
    return out


def reliability_for_card(card, G, T=None, proxy_delta="auto"):
    """Per-line reliability for a rice or canola model of the released models record.

    LIN-G and WK models: PEV reliability with the model's own kernel, training lines and delta (exact).
    Canola LIN-GT/BLEND: PEV reliability of the stored GBLUP component (exact for that component).
    Other model types: GBLUP proxy, with proxy_delta = "auto" (rice: REML delta of the metabolite on the training
    lines of the record) or a given delta; relatedness indices in every case. G (and T for WK) in model feature order."""
    ctx = _Context(card["dataset"], G, T)
    out = _card_reliability(card, ctx, proxy_delta)
    loo = float(ctx.d.get("relatedness_loo_q05", np.nan))
    out.update(relatedness_indices(ctx.KG_x, ctx.KG_xx, np.diag(ctx.K_all), loo_q05=loo))
    return out


# ------------------------------------------------------------------------------------------ one value per line
class LineReliability(dict):
    """{line: mean reliability} with a short description of how it was obtained (attribute `note`) and the number of
    models of each basis (attribute `basis`)."""

    def __init__(self, values=(), note="", basis=None):
        super().__init__(values)
        self.note = note
        self.basis = dict(basis or {})


_BASIS_LABEL = {"exact (model kernel)": "exact", "exact (LIN-G)": "exact", "exact (WK kernel)": "exact",
                "GBLUP component of the model": "exact for the GBLUP component", "GBLUP proxy": "GBLUP proxy"}


def _summary(basis, n_models, n_without):
    parts = [f"{n} {label}" for label, n in sorted(basis.items(), key=lambda kv: -kv[1])]
    text = (f"mean over the {sum(basis.values())} models used for the line in this dataset that have a reliability ("
            + ", ".join(parts) + ")")
    if n_without:
        text += (f"; {n_without} of the {n_models} models used have no reliability (no GBLUP component and no "
                 "GBLUP proxy) and are not counted")
    if basis.get("GBLUP proxy"):
        text += ("; GBLUP proxy: for models that are not GBLUP (ENET, KRR, LIN-T, LIN-GT without a stored GBLUP "
                 "component) the reliability of the GBLUP model of the same metabolite on the same training lines")
    return text


def line_reliability(dataset, lines, G=None, T=None, model_ids=None, min_coverage=0.9):
    """One reliability value per line: the mean, over the models used for the line in `dataset`, of the per-line
    reliability of each model (exact for LIN-G and WK, of the GBLUP component for canola LIN-GT and BLEND, the GBLUP
    proxy for the other rice model types and for trained models that are not GBLUP). Models without a value (canola
    WK, ENET and KRR; maize models) and not-predictable models (their output is the training mean) are not counted;
    lines without any value, and lines with less than `min_coverage` of the markers, get no value.

    This is the per-line mean reliability whose terciles were compared in the held-out tests (docs/reliability.md):
    use it to rank lines within the population, not as an estimate of the accuracy.
    Hook of cropmetacast predict --species (oneclick.py); G and T are aligned to `lines` in model feature order.
    Returns a LineReliability ({line: value}, with .note and .basis)."""
    from .. import multispecies as ms
    lines = list(lines)
    d = ms.datasets().get(dataset)
    if d is None:
        return LineReliability(note="not computed: per-line reliability is available for the rice and canola models "
                                    "and for models trained with cropmetacast train, not for the maize (CUBIC) models; "
                                    "the relatedness columns show how close each line is to the training lines")
    if G is None:
        return LineReliability(note="not computed: no genotypes were supplied for this dataset")
    G = np.asarray(G, float)
    if G.ndim != 2 or len(G) != len(lines):
        raise ValueError("G must have one row per line.")
    T = None if T is None else np.asarray(T, float)
    ids = list(model_ids) if model_ids is not None else [s["id"] for s in ms.summaries(d.get("species") or "rice")
                                                          if s["dataset"] == dataset]
    cards = [ms.get_card(m) for m in ids]
    cards = [c for c in cards if not c.get("no_predictive_signal")]
    n_skip = len(ids) - len(cards)
    ok = np.isfinite(G).mean(axis=1) >= float(min_coverage)
    if not ok.any() or not cards:
        return LineReliability(note="not computed: no line had enough markers (input check)" if cards else
                               "not computed: no predictable model was applied to these lines")
    rows_ok = np.flatnonzero(ok)
    t_rows = None if T is None else T[rows_ok]
    if d.get("kind") == "trained":
        from .bundle import trained_reliabilities
        values, bases = trained_reliabilities(cards, G[rows_ok], t_rows)
    else:
        ctx = _Context(dataset, G[rows_ok], t_rows)
        values, bases = [], []
        for card in cards:
            try:
                res = _card_reliability(card, ctx)
            except ValueError:            # e.g. a WK model without expression data: not used for these lines
                res = dict(reliability=None, reliability_basis="not available")
            values.append(res["reliability"])
            bases.append(res["reliability_basis"])
    stack, basis, n_without = [], {}, 0
    t_present = None if t_rows is None else np.isfinite(t_rows).any(axis=1)
    for card, v, b in zip(cards, values, bases):
        if v is None:
            n_without += 1
            continue
        v = np.asarray(v, float)
        if "T" in card["input_layers"] and t_present is not None:
            v = np.where(t_present, v, np.nan)          # models that need expression are not used without it
        if np.isnan(v).all():
            n_without += 1
            continue
        stack.append(v)
        label = _BASIS_LABEL.get(b, b)
        basis[label] = basis.get(label, 0) + 1
    if not stack:
        return LineReliability(note=f"not computed: none of the {len(cards)} predictable models used has a per-line "
                                    "reliability (canola WK, ENET and KRR models have none); the relatedness columns "
                                    "show how close each line is to the training lines")
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(np.vstack(stack), axis=0)
    out = {lines[i]: float(v) for i, v in zip(rows_ok, mean) if np.isfinite(v)}
    note = _summary(basis, len(cards), n_without)
    if n_skip:
        note += f"; {n_skip} not-predictable models (output = training mean) are not counted"
    return LineReliability(out, note=note, basis=basis)
