"""Tests of cropmetacast.train (simulated data; no models record needed)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from cropmetacast.train import expectation as E
from cropmetacast.train import reliability as R
from cropmetacast.train import pipeline as P
from cropmetacast.train import _production as rl
from cropmetacast.train import bundle as B
from cropmetacast.train import train, train_arrays, register_cli, run_cli, PRODUCTION_LIB_SHA256
from cropmetacast.train.io import assemble, read_genotypes

import train_simdata as S

ROOT = Path(__file__).resolve().parents[1]


def test_production_lib_is_the_analysis_file():
    lib = ROOT / "src/cropmetacast/train/_production.py"
    assert hashlib.sha256(lib.read_bytes()).hexdigest() == PRODUCTION_LIB_SHA256
    src = ROOT / "analysis/11_production_models/rice_production_lib.py"
    if src.exists():
        assert src.read_bytes() == lib.read_bytes()


def test_expectation_formulas():
    assert E.expected_r2(0.5, 200, 50) == pytest.approx(0.5 * 100 / 150)
    assert E.a1(0.2) == pytest.approx(0.574 * 0.2 - 0.019)
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, 500))
    K = Z @ Z.T / 500
    off = (K / np.mean(np.diag(K)))[np.triu_indices(60, 1)]
    assert E.m_e(K) == pytest.approx(1 / off.var())


def test_grm_methods_and_cross_kernel():
    ids, markers, G, Y, T, new = S.simulate(seed=3)
    for method in ("standardized", "vanraden1"):
        K, st = E.build_grm(G, method)
        Kx, d = E.cross_kernel(st, G[:50], G[50:])
        assert np.allclose(Kx, K[50:, :50], atol=1e-10)
        assert np.allclose(d, np.diag(K)[50:], atol=1e-10)
    K1, _ = E.grm_standardized(G)
    n = len(K1)
    P_ = np.eye(n) - 1.0 / n
    assert np.trace(P_ @ K1 @ P_) / (n - 1) == pytest.approx(1.0)


def test_h2_ranks_simulated_heritability():
    ids, markers, G, Y, T, new = S.simulate(n=200, n_new=0, seed=5, q=6)
    K, _ = E.grm_standardized(G)
    rows = np.arange(200)
    h = [E.reml_h2(K, rows, Y[:, j])["h2"] for j in range(6)]
    assert h[-1] > h[0]


def _pev_bruteforce(K, tr, x, delta):
    """var(g_x - g_hat_x)/sg with GLS intercept, from the explicit joint covariance."""
    Ktt = K[np.ix_(tr, tr)]
    V = Ktt + delta * np.eye(len(tr))
    Vi = np.linalg.inv(V)
    one = np.ones(len(tr))
    Pm = Vi - np.outer(Vi @ one, one @ Vi) / (one @ Vi @ one)
    k = K[np.ix_(x, tr)]
    # g_hat = k P y ; var(g_hat) = k P V P k' ; cov(g_hat, g) = k P k'
    var_hat = np.diag(k @ Pm @ V @ Pm @ k.T)
    cov = np.diag(k @ Pm @ k.T)
    return K[x, x] - 2 * cov + var_hat


def test_pev_reliability_matches_bruteforce():
    ids, markers, G, Y, T, new = S.simulate(n=70, n_new=0, seed=7)
    K, _ = E.grm_standardized(G)
    tr, x = np.arange(55), np.arange(55, 70)
    for delta in (0.1, 1.0, 10.0):
        pev = _pev_bruteforce(K, tr, x, delta)
        assert np.allclose(R.pev_ratio(K[np.ix_(tr, tr)], K[np.ix_(x, tr)], np.diag(K)[x], delta), pev, atol=1e-9)
        rel = R.gblup_reliability(K[np.ix_(tr, tr)], K[np.ix_(x, tr)], np.diag(K)[x], delta)
        assert np.allclose(rel, np.clip(1 - pev / np.diag(K)[x], 0, 1), atol=1e-9)
    # a copy of a training line is more reliable than an unrelated line; more data (smaller delta) raises reliability
    Gc = np.vstack([G[:55], G[[0]], np.random.default_rng(1).integers(0, 3, size=(1, G.shape[1]))])
    Kc, _ = E.grm_standardized(Gc)
    r = R.gblup_reliability(Kc[:55, :55], Kc[55:, :55], np.diag(Kc)[55:], 1.0)
    assert r[0] > r[1]
    r_lo = R.gblup_reliability(Kc[:55, :55], Kc[55:, :55], np.diag(Kc)[55:], 10.0)
    assert np.all(r >= r_lo - 1e-12)


def test_interval_rank_order_statistic():
    y = np.arange(100, dtype=float)
    pred = y + np.tile(np.arange(10, dtype=float), 10)
    folds = [[(None, np.arange(i, 100, 5)) for i in range(5)]]
    iv = P.interval_rank([pred], y, folds)
    res = np.sort(np.abs(y - pred))
    assert iv["q90"] == res[int(np.ceil(101 * 0.9)) - 1]


@pytest.fixture(scope="module")
def simdir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sim")
    S.write_csv(tmp)
    return tmp


@pytest.fixture(scope="module")
def run_gt(simdir):
    out = simdir / "out_gt"
    res = train(simdir / "geno.csv", simdir / "met.csv", simdir / "tx.csv", out=out, dataset="SIM", species="test",
                tissue="leaf", n_jobs=1, log=lambda *a: None)
    return res, out


def test_assemble_lines(simdir):
    d = assemble(simdir / "geno.csv", simdir / "met.csv", simdir / "tx.csv", log=lambda *a: None)
    assert len(d.ids) == 90 and len(d.new_pos) == 15 and len(d.train_pos) == 75
    assert d.G.shape[1] <= 400 and d.T.shape == (90, 120)


def test_end_to_end_outputs(run_gt):
    res, out = run_gt
    for f in ("cropmetacast_train_report.xlsx", "train_record.json", "predictions.csv", "lower_90.csv", "upper_90.csv",
              "reliability.csv", "predictability.csv", "line_relatedness.csv"):
        assert (out / f).exists()
    book = pd.ExcelFile(out / "cropmetacast_train_report.xlsx")
    assert {"README", "Predictability", "Predictions", "Lower_90", "Upper_90", "Reliability", "Line_relatedness",
            "Excluded", "Run"} <= set(book.sheet_names)
    pf = pd.read_excel(book, "Predictability")
    for c in ("h2", "N", "M_e", "E_D", "A1_reference", "r_random", "R2_random", "r_genetic", "R2_genetic", "selected_model",
              "interval_halfwidth_90", "interval_coverage_90", "predictive_ability", "recommendation"):
        assert c in pf.columns
    assert set(pf.selected_model) <= set(P.CANDIDATE_ORDER)
    pred = pd.read_csv(out / "predictions.csv", index_col=0)
    assert (pred.line_type == "new line").sum() == 15
    rel = pd.read_csv(out / "reliability.csv", index_col=0).drop(columns="line_type").to_numpy(float)
    assert np.nanmin(rel) >= 0 and np.nanmax(rel) <= 1
    rec = json.loads((out / "train_record.json").read_text())
    assert rec["n_new_lines"] == 15 and len(rec["metabolites"]) == 6
    # predictions only where the value is missing; no-signal metabolites get the training mean
    table = {r["metabolite"]: r for r in res["table"]}
    for j, name in enumerate(res["names"]):
        col = res["pred"][:, j]
        assert np.all(np.isfinite(col) == ~np.isfinite(res["Y"][:, j]))
        if table[name]["no_predictive_signal"]:
            assert np.allclose(col[np.isfinite(col)], table[name]["training_mean"])


def test_cards_and_bundles_reproduce_predictions(run_gt):
    res, out = run_gt
    models = out / "models"
    idx = json.loads((models / "registry/index_trained.json").read_text())
    data = assemble(out.parent / "geno.csv", out.parent / "met.csv", out.parent / "tx.csv", log=lambda *a: None)
    new = data.new_pos
    for j, entry in enumerate(idx["models"]):
        card = json.loads((models / entry["card_path"]).read_text())
        for key in ("cv_metrics", "conformal", "selected_family", "bundle_sha256", "dependencies", "signal_check",
                    "no_predictive_signal", "expectation", "input_layers"):
            assert key in card
        got = B.predict_card(models, card, G=data.G[new], T=data.T[new])
        jj = res["names"].index(card["target"])
        want = res["training_fit"][new, jj]
        assert np.allclose(got["prediction_model"], want, rtol=1e-8, atol=1e-8), card["selected_family"]
        assert np.allclose(got["reliability"], res["reliability"][new, jj], atol=1e-8)
        if not card["no_predictive_signal"]:
            assert np.allclose(got["upper_90"] - got["prediction"], card["conformal"]["q90"])


def test_supplied_folds_reproduce_production_worker(simdir):
    """With the same folds and seeds, the pipeline gives the outer predictions of
    rice_production_lib.fit_all_candidates_multi (the production worker) for every target and fold."""
    data = assemble(simdir / "geno.csv", simdir / "met.csv", simdir / "tx.csv", log=lambda *a: None)
    # restrict to the training lines so that all lines are in the outer folds, as in the production bundles
    tp = data.train_pos
    data.ids = [data.ids[i] for i in tp]
    data.G, data.T, data.Y = data.G[tp], data.T[tp], data.Y[tp]
    data.train_pos, data.new_pos = np.arange(len(tp)), np.arange(0)
    n = len(tp)
    folds = dict(n=n, random_folds=[[(a.tolist(), b.tolist()) for a, b in rl.random_folds(n, 5, seed=11 + r)] for r in range(2)],
                 genetic_folds=[(a.tolist(), b.tolist()) for a, b in rl.random_folds(n, 5, seed=99)])
    res = P.run(data, folds=folds, grid="v1.1", targets=[0, 3], log=lambda *a: None)
    K_G, _ = E.grm_standardized(data.G)
    K_T = rl.linear_kernel_from_raw(data.T)
    plan = rl.GridPlan(("v1.1",))
    for s, code in (("random0", 1), ("genetic", 3)):
        rf = folds["random_folds"][0] if s == "random0" else folds["genetic_folds"]
        for jj, ti in enumerate(res["kept"]):
            for fi, (a, b) in enumerate(rf):
                levels = rl.build_levels(np.asarray(a), np.asarray(b), inner_seed=[20261133, 3, code, jj, fi])
                out = rl.fit_all_candidates_multi(res["Y"][:, jj], levels, K_G, K_T=K_T, Traw=data.T.astype(np.float32),
                                                  Graw=data.G.astype(np.float32), plan=plan, outer_cache={})
                results, best = out["v1.1"]
                assert np.allclose(res["oof"][s][jj, b], results[best]["pred"], rtol=1e-10, atol=1e-10)


def test_cli_registration(simdir, tmp_path):
    parser = argparse.ArgumentParser(prog="cropmetacast")
    sub = parser.add_subparsers(dest="command")
    register_cli(sub)
    args = parser.parse_args(["train", "--genotypes", str(simdir / "geno.csv"), "--metabolites", str(simdir / "met.csv"),
                              "--out", str(tmp_path / "cli"), "--candidates", "LIN-G,ENET", "--n-jobs", "1",
                              "--dataset", "SIMCLI"])
    status = args._run(args)
    assert status["status"] == "OK" and status["n_metabolites"] == 6
    pf = pd.read_csv(tmp_path / "cli/predictability.csv")
    assert set(pf.selected_model) <= {"LIN-G", "ENET"}
    bad = parser.parse_args(["train", "--genotypes", str(simdir / "met.csv"), "--metabolites", str(simdir / "met.csv"),
                             "--out", str(tmp_path / "bad")])
    assert bad._run(bad)["status"] == "REFUSE"


def test_genotype_readers(tmp_path):
    ids, markers, G, Y, T, new = S.simulate(n=40, n_new=0, m=60, seed=2)
    G = np.nan_to_num(G, nan=0.0)
    np.savez(tmp_path / "g.npz", G=G, ids=np.asarray(ids, str), marker_names=np.asarray(markers, str))
    a = read_genotypes(tmp_path / "g.npz")
    assert a[0] == ids and np.array_equal(a[2], G)
    pd.DataFrame(G.T, index=pd.Index(markers, name="marker"), columns=ids).to_csv(tmp_path / "gt.csv")
    b = read_genotypes(tmp_path / "gt.csv", orientation="markers_by_lines")
    assert b[0] == ids and np.allclose(b[2], G)
    gt = {0: "0/0", 1: "0/1", 2: "1/1"}
    with open(tmp_path / "g.vcf", "w") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for k in range(G.shape[1]):
            f.write(f"1\t{1000 + k}\t.\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gt[int(v)] for v in G[:, k]) + "\n")
    c = read_genotypes(tmp_path / "g.vcf")
    assert c[0] == ids and np.array_equal(c[2], G)
