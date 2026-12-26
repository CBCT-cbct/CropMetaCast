"""Summarize (patched 2026-11-25: stable crc32 bootstrap seed; constant predictions scored r = 0): panel medians of r(M_sep), r(M_pool), r(M_mk); D_pool, D_mk (median over
targets of paired per-target differences); paired bootstrap over target-group lines (B=2000, seed
20261127, "conditional on the fitted models"); w-choice distribution for M_mk.

Point estimate AND bootstrap interval use the SAME estimator: group_statistics.averaged_r(pred, y,
counts), which (a) concatenates the 5 outer-fold-repeat OOF vectors, computing one Pearson r per
repeat, then averages the 5 r's -- exactly the protocol's "concatenate the five folds, compute
r, average over repeats" -- and (b) for the bootstrap, resamples TARGET LINES (multinomial weights per
repeat) and applies the identical per-repeat-then-average formula to each resample. This keeps the
point estimate and its own interval numerically consistent (lead analyst instruction, 2026-11-13:
earlier analysis's point estimates fell outside their own CI because the CI there used only repeat 5 of 5
while the point estimate averaged all 5 -- here both use all 5 repeats throughout).

Writes out/tables/pooled_estimands.csv, pooled_per_target.csv, pooled_w_choice.csv.
"""
from __future__ import annotations
import os, sys, json, csv, glob, warnings, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pooled_lib as C
import group_statistics as S22

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
CELLS = os.environ.get("R27C_CELLS", os.path.join(OUT, "cells"))
TABLES = os.environ.get("R27C_TABLES", os.path.join(OUT, "tables"))
os.makedirs(TABLES, exist_ok=True)

COND_SEED = 20261127
B = 2000


def stable_seed(name):
    """PATCH 2026-11-25: Python's built-in str hash is salted per process (PYTHONHASHSEED), so
    hash(target_name) gave a different bootstrap stream in every run. crc32 is stable."""
    return zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF


def constant_prediction(pred, y):
    """PATCH 2026-11-25: True if any repeat's out-of-fold prediction vector is constant on the
    scored lines (the case where averaged_r returns NaN). Such a target is scored r = 0, not
    dropped (policy: constant predictions are scored r = 0)."""
    for q in range(pred.shape[0]):
        v = np.isfinite(y[q]); p = pred[q][v]
        if np.all(np.isfinite(p)) and (p @ p - p.sum() ** 2 / len(p)) <= 1e-15:
            return True
    return False


def panel_ci(dist):
    dist = np.asarray(dist, dtype=float)
    if np.all(np.isnan(dist)):
        return float("nan"), float("nan")
    return float(np.nanpercentile(dist, 2.5)), float(np.nanpercentile(dist, 97.5))


def run():
    real_meta = C.load_real_meta()

    estimand_rows = []
    per_target_rows = []
    w_rows = []

    for dataset in ("AMP", "WiDiv", "canola"):
        ds = C.Dataset(dataset, real_meta)
        for di, direction in enumerate(ds.directions):
            direction_str = f"{direction['source_group']}->{direction['target_group']}"
            cells = []
            for t in ds.targets:
                target_name = t["name"]
                fp = os.path.join(CELLS, f"{dataset}_{di}_" +
                                   target_name.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '') + ".npz")
                if not os.path.exists(fp):
                    continue
                cell = np.load(fp, allow_pickle=True)
                if str(cell["na_reason"]) not in ("", "None"):
                    continue
                cells.append((target_name, cell))
            if not cells:
                continue

            for layer in ("G", "T"):
                r_sep_list, r_pool_list, r_mk_list = [], [], []
                d_pool_list, d_mk_list = [], []
                ci_cache = {}
                for target_name, cell in cells:
                    y = cell["y_true"]  # (5, n_target)
                    oof_sep = cell[f"oof_sep_{layer}"]
                    oof_pool = cell[f"oof_pool_{layer}"]
                    oof_mk = cell[f"oof_mk_{layer}"]
                    n_lines = y.shape[1]
                    counts_point = np.ones((1, n_lines))
                    r_sep = 0.0 if constant_prediction(oof_sep, y) else float(S22.averaged_r(oof_sep[:, :, None], y, counts_point)[0, 0])
                    r_pool = 0.0 if constant_prediction(oof_pool, y) else float(S22.averaged_r(oof_pool[:, :, None], y, counts_point)[0, 0])
                    r_mk = 0.0 if constant_prediction(oof_mk, y) else float(S22.averaged_r(oof_mk[:, :, None], y, counts_point)[0, 0])
                    r_sep_list.append(r_sep); r_pool_list.append(r_pool); r_mk_list.append(r_mk)
                    d_pool_list.append(r_pool - r_sep); d_mk_list.append(r_mk - r_sep)
                    per_target_rows.append(dict(dataset=dataset, direction=direction_str, layer=layer,
                                                 target=target_name, n_target_lines=n_lines,
                                                 r_Msep=r_sep, r_Mpool=r_pool, r_Mmk=r_mk,
                                                 D_pool=r_pool - r_sep, D_mk=r_mk - r_sep))

                # Some per-target r's are undefined (degenerate: near-zero variance in a tiny
                # validation fold, inherited group_statistics.averaged_r/pearson convention of
                # returning NaN rather than a number) -- expected for WiDiv's small target groups
                # (protocol's own "descriptive supplement" caveat). Panel medians use nanmedian
                # (skip the undefined targets) rather than propagating NaN to the whole panel;
                # the count of degenerate targets is reported alongside.
                # PATCH 2026-11-25: count of targets whose M_sep predictions are constant (now scored r = 0)
                n_degenerate_sep = int(sum(constant_prediction(cell["oof_sep_" + layer], cell["y_true"]) for _, cell in cells))
                panel_r_sep = float(np.nanmedian(r_sep_list))
                panel_r_pool = float(np.nanmedian(r_pool_list))
                panel_r_mk = float(np.nanmedian(r_mk_list))
                panel_d_pool = float(np.nanmedian(d_pool_list))
                panel_d_mk = float(np.nanmedian(d_mk_list))

                # paired bootstrap over target-group lines PER TARGET (each target has its own line
                # panel/size), then take the median-over-targets distribution across the B draws.
                boot_r_sep = np.zeros((B, len(cells)))
                boot_r_pool = np.zeros((B, len(cells)))
                boot_r_mk = np.zeros((B, len(cells)))
                for ti, (target_name, cell) in enumerate(cells):
                    y = cell["y_true"]
                    n_lines = y.shape[1]
                    rng = np.random.default_rng([COND_SEED, stable_seed(target_name), ti])
                    counts = rng.multinomial(n_lines, np.full(n_lines, 1.0 / n_lines), size=B).astype(float)
                    for arr, key in ((boot_r_sep, "sep"), (boot_r_pool, "pool"), (boot_r_mk, "mk")):
                        P = cell[f"oof_{key}_{layer}"]
                        arr[:, ti] = 0.0 if constant_prediction(P, y) else S22.averaged_r(P[:, :, None], y, counts)[:, 0]
                boot_d_pool = boot_r_pool - boot_r_sep
                boot_d_mk = boot_r_mk - boot_r_sep

                # Some bootstrap draws can be all-degenerate across every target (e.g. WiDiv
                # Popcorn T layer); nanmedian/nanpercentile correctly yield NaN there, which
                # panel_ci then skips -- the "All-NaN slice" warning is expected, not a bug.
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    ci_r_sep = panel_ci(np.nanmedian(boot_r_sep, axis=1))
                    ci_r_pool = panel_ci(np.nanmedian(boot_r_pool, axis=1))
                    ci_r_mk = panel_ci(np.nanmedian(boot_r_mk, axis=1))
                    ci_d_pool = panel_ci(np.nanmedian(boot_d_pool, axis=1))
                    ci_d_mk = panel_ci(np.nanmedian(boot_d_mk, axis=1))

                estimand_rows.append(dict(
                    dataset=dataset, direction=direction_str, layer=layer, n_targets=len(cells),
                    n_degenerate_Msep=n_degenerate_sep,
                    median_r_Msep=panel_r_sep, r_Msep_ci_low=ci_r_sep[0], r_Msep_ci_high=ci_r_sep[1],
                    median_r_Mpool=panel_r_pool, r_Mpool_ci_low=ci_r_pool[0], r_Mpool_ci_high=ci_r_pool[1],
                    median_r_Mmk=panel_r_mk, r_Mmk_ci_low=ci_r_mk[0], r_Mmk_ci_high=ci_r_mk[1],
                    D_pool=panel_d_pool, D_pool_ci_low=ci_d_pool[0], D_pool_ci_high=ci_d_pool[1],
                    D_mk=panel_d_mk, D_mk_ci_low=ci_d_mk[0], D_mk_ci_high=ci_d_mk[1],
                    B=B, label="conditional on the fitted models (paired bootstrap over target lines, same averaged_r estimator as the point estimate)",
                ))

            # w-choice distribution (per dataset/direction, across targets/folds/repeats, both layers)
            for layer in ("G", "T"):
                counts_by_w = {w: 0 for w in C.W_GRID}
                total = 0
                for target_name, cell in cells:
                    wc = cell[f"w_chosen_{layer}"].ravel()
                    for w in C.W_GRID:
                        counts_by_w[w] += int(np.sum(np.isclose(wc, w)))
                    total += wc.size
                for w in C.W_GRID:
                    w_rows.append(dict(dataset=dataset, direction=direction_str, layer=layer, w=w,
                                        count=counts_by_w[w], fraction=counts_by_w[w] / total if total else None))

    def write_csv(path, rows):
        if not rows:
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    write_csv(os.path.join(TABLES, "pooled_estimands.csv"), estimand_rows)
    write_csv(os.path.join(TABLES, "pooled_per_target.csv"), per_target_rows)
    write_csv(os.path.join(TABLES, "pooled_w_choice.csv"), w_rows)
    print(f"wrote {len(estimand_rows)} estimand rows, {len(per_target_rows)} per-target rows, {len(w_rows)} w-choice rows")
    return estimand_rows, per_target_rows, w_rows


if __name__ == "__main__":
    run()
