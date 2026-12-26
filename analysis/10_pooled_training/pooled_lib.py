"""Shared library: pooled vs group-specific prediction in maize/canola, built on the fixed
prior code (group_models.py / group_design.py / group_statistics.py / group_responses.py, imported unchanged).

M_sep is the prior pipeline's own train_predict(), called exactly as the prior pipeline's group_fit.py called it (same train,
eval_rows, seed, label_fn) -- this is INTENDED to reproduce the prior pipeline's stored S0f bit-for-bit; the actual
check (max abs diff vs the stored S0f predictions) is run by pooled_verify_msep.py, not here, and is a gate
that must PASS before any M_pool/M_mk result from this module is reported.

M_pool and M_mk are NEW combinations (the prior pipeline never pooled target+source training): implemented by
reusing the prior pipeline's internal ridge/REML/ensemble routines (_ridge_cv, _amp_g_cv, _segment_g_cv) UNCHANGED, but
feeding them "levels" built by _prepare_level_mk() below instead of the prior pipeline's _level(). _prepare_level_mk
calls the fixed _genotype_kernel/_expression_kernel UNCHANGED to build the (already fully preprocessed,
Gower/trace-scaled) base kernels kG/cG and kT/cT, then mixes K_w = w*K_all + (1-w)*K_within (K_within =
same kernel with cross-group entries zeroed) exactly as protocol_pooled/rice_pooled specify, then feeds K_w through
the SAME downstream algebra (_center_trace / _krr_state / _eigen / AMP RKHS construction) that the prior pipeline's
own _prepare_level uses for the unmixed kernel -- i.e. only the kernel-mixing step is new; every model-
fitting formula is the fixed prior-pipeline code, called unchanged.
"""
from __future__ import annotations
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import group_models as L
import group_design as D22
import group_statistics as S22
from group_responses import ResponseBuilder, ResponseNA

BASE_SEED = 20261122
LAYERS = ('G', 'T', 'GT', 'PC')
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

G2_INPUTS = os.environ.get("R27C_G2_INPUTS", "data/cubic/external/step18/group_transfer/g2_inputs")
REAL_INPUTS = os.environ.get("R27C_REAL_INPUTS", "data/cubic/external/step18/group_transfer/real_inputs")


def _find(name):
    for d in (REAL_INPUTS, G2_INPUTS):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def load_real_meta():
    with open(os.path.join(REAL_INPUTS, "metadata.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def load_protocol_group():
    """Only used by PC-side verification against the prior pipeline's OWN stored S0f predictions (not needed
    for fitting -- real_inputs/metadata.json is self-sufficient for Dataset)."""
    path = "work/group_transfer/out/protocol_group.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Dataset:
    """Bundles G, T, groups, ids, builder and per-target eligibility for one prior-pipeline dataset.
    Self-sufficient from real_inputs/metadata.json alone (ids/groups/targets/directions/arrays all
    present there) -- no dependency on protocol_group.json, so this class works unchanged on the server
    lane where only real_inputs/ and g2_inputs/ are mirrored."""

    def __init__(self, name, real_meta):
        self.name = name
        rd = real_meta["datasets"][name]
        self.ids = rd["ids"]
        self.groups = np.asarray(rd["groups"])
        self.n_lines = rd["n_lines"]
        self.target_names = rd["target_names"]
        self.targets = rd["targets"]  # list of dicts with 'name','eligible_rows'
        self.directions = rd["directions"]  # primary directions only (as stored in metadata)
        arrays = rd["arrays"]
        # Full RAM load (not mmap): chunked COLUMN slicing of a row-major (n,p) array is a scattered
        # read pattern that is pathologically slow against a spun-down / mechanical external drive.
        self.G = np.load(_find(arrays["G"]))
        self.T = np.load(_find(arrays["T"]))
        self.Y = np.load(_find(arrays["Y"]))
        self.C = np.load(_find(arrays["C"])) if "C" in arrays else None
        self.AA = np.load(_find(arrays["AA16"])) if "AA16" in arrays else None
        self.builder = ResponseBuilder(name, self.Y, covariates=self.C, aa_components=self.AA,
                                        target_names=self.target_names)

    def target_index(self, target_name):
        return self.target_names.index(target_name)

    def eligible_rows(self, target_name):
        for t in self.targets:
            if t["name"] == target_name:
                return np.asarray(t["eligible_rows"], dtype=int)
        raise KeyError(target_name)


def cohort_key(source_ids, target_ids):
    return S22.cohort_key(sorted(source_ids), sorted(target_ids))


def make_design(ds: Dataset, direction, eligible_rows):
    """Reproduce the prior pipeline's group_design.generate() call exactly as group_fit.make_plan() did for a
    PRIMARY direction (cg=ds.groups unchanged; K=None, which only disables the S0k scheme branch --
    S0/S0f/S1/S2/S3/S3L record generation and RNG draw order are completely unaffected by K)."""
    return D22.generate(ds.ids, ds.groups, eligible_rows, direction, ds.name, base=BASE_SEED, K=None)


def inner_seed_for(dataset, key, train_rows, ds: Dataset):
    ids_sorted = sorted(ds.ids[int(i)] for i in train_rows)
    return S22.seed(BASE_SEED, "inner", dataset, key, ids_sorted)


# ---------------------------------------------------------------------------
# Kw-mixed kernel preparation (the only new algebra; everything else below
# calls fixed group_models functions unchanged).
# ---------------------------------------------------------------------------

def _mix(k_train, c_cross, mask_tr, mask_cross, w):
    if w == 1.0:
        return k_train, c_cross
    k_within = np.where(mask_tr, k_train, 0.0)
    c_within = np.where(mask_cross, c_cross, 0.0)
    if w == 0.0:
        return k_within, c_within
    return w * k_train + (1.0 - w) * k_within, w * c_cross + (1.0 - w) * c_within


_BASE_KERNEL_CACHE = {}


def clear_base_kernel_cache():
    _BASE_KERNEL_CACHE.clear()


def _base_kernels(G, T, tr_arr, dataset, cache=None):
    """w-independent part of Kw-mixed level prep: the fixed _genotype_kernel/_expression_kernel
    calls, memoised by (dataset, tr contents) so the 5 w's (and, within a cohort, targets sharing the
    same eligible rows / training set) reuse one kernel build instead of rebuilding per w."""
    cache = _BASE_KERNEL_CACHE if cache is None else cache
    key = (dataset, id(G), id(T), tr_arr.tobytes())
    if key in cache:
        return cache[key]
    kG, cG, diagG, gi = L._genotype_kernel(G, tr_arr, dataset)
    kT, cT, ti = L._expression_kernel(T, tr_arr, L._t_kind(T, dataset))
    value = (kG, cG, diagG, gi, kT, cT, ti)
    cache[key] = value
    return value


def prepare_level_mk(G, T, tr, dataset, w, groups_global, cache=None):
    """Kw-mixed analogue of group_models._prepare_level, restricted to the G and T layers (no PC/GT;
    protocol_pooled scope is G and T only). The w-independent kernel build is cached across w's."""
    tr_arr = np.asarray(tr, dtype=int)
    kG, cG, diagG, gi, kT, cT, ti = _base_kernels(G, T, tr_arr, dataset, cache=cache)
    g_tr = groups_global[tr_arr]
    mask_tr = (g_tr[:, None] == g_tr[None, :])
    mask_cross = (groups_global[:, None] == g_tr[None, :])
    KwG, CwG = _mix(kG, cG, mask_tr, mask_cross, w)
    KwT, CwT = _mix(kT, cT, mask_tr, mask_cross, w)
    result = dict(T=L._krr_state(KwT, CwT), info=dict(**gi, **ti, n_training=len(tr_arr), w=w))
    if dataset == "AMP":
        g_states = []
        kg, cg = L._center_trace(KwG, CwG)
        g_states.append(L._krr_state(kg, cg))
        dtr = np.maximum(diagG[tr_arr, None] + diagG[None, tr_arr] - 2.0 * KwG, 0.0)
        dtr = (dtr + dtr.T) * 0.5
        np.fill_diagonal(dtr, 0.0)
        dall = np.maximum(diagG[:, None] + diagG[None, tr_arr] - 2.0 * CwG, 0.0)
        med = float(np.median(dtr[np.triu_indices(len(tr_arr), 1)]))
        if not np.isfinite(med) or med <= 1e-12:
            raise ValueError("Degenerate median training GRM distance")
        for h in L.AMP_H:
            kr, cr = L._center_trace(np.exp(-h * dtr / med), np.exp(-h * dall / med))
            g_states.append(L._krr_state(kr, cr))
        result["G"] = g_states
        result["info"]["RKHS_training_median_distance"] = med
    else:
        dg, Ug = L._eigen(KwG)
        result["G"] = dict(d=dg, U=Ug, cross=CwG)
    return result


def train_predict_mk(G, T, train, eval_rows, w, groups_global, *, dataset, seed, label_fn, inner=None,
                      cache=None):
    """Kw-mixed analogue of group_models.train_predict, G+T layers only, reusing the fixed
    _ridge_cv / _amp_g_cv / _segment_g_cv unchanged on levels built by prepare_level_mk."""
    tr, ev = np.asarray(train, dtype=int), np.asarray(eval_rows, dtype=int)
    inner_parts = L.make_inner(tr, seed, dataset) if inner is None else \
        [(np.asarray(a, int), np.asarray(b, int)) for a, b in inner]

    def labels(a, b):
        ya, yb = label_fn(a, b)
        ya, yb = L._as2d(ya), L._as2d(yb)
        return ya, yb

    outer_labels = labels(tr, ev)
    responses = {"parts": inner_parts, "labels": [labels(a, b) for a, b in inner_parts], -1: outer_labels}
    levels = [prepare_level_mk(G, T, a, dataset, w, groups_global, cache=cache) for a, _ in inner_parts] + \
             [prepare_level_mk(G, T, tr, dataset, w, groups_global, cache=cache)]
    Tpred, Toof, Tinfo = L._ridge_cv(levels, responses, tr, ev, "T", dataset)
    if dataset == "AMP":
        Gpred, Goof, Ginfo = L._amp_g_cv(levels, responses, tr, ev)
    else:
        Gpred, Goof, Ginfo = L._segment_g_cv(levels, responses, tr, ev)
    for name, arr in (("T", Tpred), ("G", Gpred)):
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"Nonfinite {name} predictions (w={w})")
    return dict(G=Gpred, T=Tpred, G_oof=Goof, T_oof=Toof, G_info=Ginfo, T_info=Tinfo,
                y_train=outer_labels[0][:, 0])


# ---------------------------------------------------------------------------
# M_pool / M_mk group-centred response (deviation, generalising the prior pipeline's
# B1: native response fit ONCE on the pooled training set -- covariates, if
# any, refit on train_pool, matching "preprocessing refitted on [this]
# training set" -- then centred by the target fold's own training mean
# (target rows) or by the mean over ALL source lines (source rows), and the
# SAME centred values reused for every inner split within this fold-instance
# (not re-centred per inner split), exactly mirroring the prior pipeline's rice_pooled_main.py
# use of one fixed `yc` per outer fold).
# ---------------------------------------------------------------------------

def make_pool_label_fn(ds: "Dataset", target_idx, target_group, train_pool, target_train_fold,
                        avail_source, eval_rows):
    cols = [target_idx]
    extra = np.asarray(eval_rows, dtype=int)
    y_tr, y_ev = ds.builder.native(train_pool, extra, cols)
    pos_tr = {int(r): i for i, r in enumerate(train_pool)}
    mu_t = float(y_tr[[pos_tr[int(r)] for r in target_train_fold], 0].mean())
    mu_s = float(y_tr[[pos_tr[int(r)] for r in avail_source], 0].mean())
    is_target_tr = ds.groups[np.asarray(train_pool, dtype=int)] == target_group
    yc_tr = y_tr[:, 0].copy()
    yc_tr[is_target_tr] -= mu_t
    yc_tr[~is_target_tr] -= mu_s
    yc_ev = y_ev[:, 0] - mu_t  # eval rows are always target-group test rows
    val_map = dict(zip((int(r) for r in train_pool), yc_tr))
    val_map.update(dict(zip((int(r) for r in extra), yc_ev)))

    def label_fn(a, b):
        ya = np.array([[val_map[int(r)]] for r in a], dtype=float)
        yb = np.array([[val_map[int(r)]] for r in b], dtype=float)
        return ya, yb

    return label_fn, mu_t, mu_s


def inner_mse(oof, y_train):
    """Mean squared error of the returned inner-CV oof vs the true pooled training response
    (the same `outer_labels[0]` _ridge_cv/_amp_g_cv/_segment_g_cv already use for their own internal
    alpha/delta selection) -- the uniform w-selection criterion used for ALL three layers/families
    (T ridge, AMP G ensemble, REML G), generalising the prior pipeline's B2 (which only ever had a ridge G arm
    with its own inner_mse) to a family-agnostic form: whatever the inherited fitting method returns
    as oof, compare it to ground truth the same way for every w."""
    return float(np.mean((np.asarray(oof).reshape(-1) - np.asarray(y_train).reshape(-1)) ** 2))
