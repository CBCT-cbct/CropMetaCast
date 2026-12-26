"""rice_stage_release.py -- release-format bundles and cards of one rice dataset after the nested selection was
re-run with the corrected (v1.1) grids, written to a staging directory (the release is not touched).

Cards: every released card of the dataset is copied and only its model-dependent fields are replaced:
selected family (with the family-dependent fields model_label, input_layers, fallbacks, feature_ids and the
dependency list taken from a released card of the same dataset and family), cross-validation metrics and the
interval (numbers recomputed with the released aggregation code: rice_production_aggregate.honest_accuracy_table
and cv_plus_intervals, read from the tables written by rice_production_cards.py), the bundle reference and
hash, and the predictive-signal check (prediction SD over the training lines / SD of the training labels,
rule and threshold as released). Narrative fields are kept as released.

Bundles: the candidate bundle of each model (rice_production_cards.py output for ENET / KRR / WK / LIN-G, the
re-export of rice210_lingt_export.py for LIN-G+T, the genotype-only fallback written from the fallback
parameters with rice_production_aggregate.save_model_bundle) is compared array by array with the released
bundle; the released file is kept when every array is identical, otherwise the candidate is staged.

Genotype-only fallback cards (Rice210): kept for every model whose staged family uses the transcriptome; their
cross-validation metrics and interval come from rice210_gonly_fallback_metrics.py (corrected grids). Fallback
cards of models whose staged family is genotype-only are dropped (listed in the summary).

Usage:
  python rice_stage_release.py --dataset DS --production-code CODE --release-cards CARDS --release-bundles DIR [DIR ...]
      --changes model_changes_DS.csv --accuracy DS_accuracy.csv --conformal DS_conformal.csv --final-npz DS_final.npz
      --data DS.npz --builder-models MODELS [--lingt-models EXPORT/models [RELEASED_BUNDLES]] [--fallback-json FALLBACK.json]
      [--fallback-json-v1-0 FALLBACK_V1_0.json --fallback-json-release RELEASED_FALLBACK.json]
      [--fallback-metrics FALLBACK_METRICS.csv] --checked YYYY-MM-DD --dest STAGING
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# text label of the LIN-G+T export format: the released bundles carry the label of the pipeline version that
# wrote them, the released export code writes "production_rice210_lingt_reexport_v2"; it is not model content
LABEL_ARRAYS = ("export_format",)


def arrays_identical(a_path, b_path, numeric_only=False, ignore=()):
    """True when both files hold the same arrays (keys, dtypes, shapes, values). numeric_only: text arrays
    (descriptions) are not compared; ignore: names of text arrays that are not compared."""
    with np.load(a_path, allow_pickle=False) as a, np.load(b_path, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            return False
        for k in a.files:
            x, y = a[k], b[k]
            if (numeric_only or k in ignore) and x.dtype.kind == "U" and y.dtype.kind == "U":
                continue
            if x.dtype != y.dtype or x.shape != y.shape:
                return False
            if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                return False
    return True


def find_release_file(name, sha, dirs):
    for d in dirs:
        for p in (os.path.join(d, name), os.path.join(d, "references", name)):
            if os.path.exists(p) and sha256_file(p) == sha:
                return p
    raise FileNotFoundError(f"released file {name} with sha256 {sha[:12]} not found")


def metrics_from_tables(acc, conf):
    cvr = dict(R2=float(acc.r2_random_mean), R2_lo=float(min(acc.r2_random0, acc.r2_random1)),
               R2_hi=float(max(acc.r2_random0, acc.r2_random1)), r=float(acc.r_random_mean),
               r_lo=float(min(acc.r_random0, acc.r_random1)), r_hi=float(max(acc.r_random0, acc.r_random1)))
    cvg = dict(R2=float(acc.r2_genetic), R2_lo=float(acc.r2_genetic), R2_hi=float(acc.r2_genetic), r=float(acc.r_genetic))
    cf = dict(level=float(conf.level), q90=float(conf.q90), coverage=float(conf.coverage),
              coverage_sd=float(conf.coverage_sd), n=int(conf.n), method=str(conf.method),
              n_splits=int(conf.n_splits), calib_frac=float(conf.calib_frac))
    return cvr, cvg, cf


def apply_metrics(card, cvr, cvg, cf):
    card["cv_metrics"]["random"].update(cvr)
    card["cv_metrics"]["genetic"].update(cvg)
    if card.get("conformal") is None:
        card["conformal"] = {}
    card["conformal"].update(cf)


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--dataset", "--production-code", "--release-cards", "--changes", "--accuracy", "--conformal",
                "--final-npz", "--data", "--builder-models", "--checked", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--release-bundles", nargs="+", required=True)
    ap.add_argument("--lingt-models", nargs="+", default=[],
                    help="LIN-G+T bundle folders searched in order (re-export first; the released bundles last for "
                         "models that were not re-exported because their final fit and interval are unchanged)")
    ap.add_argument("--fallback-json", help="genotype-only fallback parameters refitted with the corrected grids")
    ap.add_argument("--fallback-json-v1-0", help="the same refit with the v1.0 grids (same code)")
    ap.add_argument("--fallback-json-release", help="released fallback parameters")
    ap.add_argument("--fallback-metrics")
    a = ap.parse_args()
    sys.path.insert(0, a.production_code)
    import rice_production_aggregate as agg  # noqa: E402

    ds = a.dataset
    z = np.load(a.data, allow_pickle=True)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    targets = [str(t) for t in z["targets"]]
    tindex = {t: i for i, t in enumerate(targets)}
    fz = np.load(a.final_npz, allow_pickle=True)
    final_pred = {str(n): np.asarray(fz["oof"][i], float) for i, n in enumerate(fz["target_names"])}
    changes = pd.read_csv(a.changes).set_index("target")
    acc = pd.read_csv(a.accuracy).set_index("target")
    conf = pd.read_csv(a.conformal).set_index("target")
    fb_params = json.load(open(a.fallback_json, encoding="utf-8")) if a.fallback_json else {}
    fb_v10 = json.load(open(a.fallback_json_v1_0, encoding="utf-8")) if a.fallback_json_v1_0 else None
    fb_rel = json.load(open(a.fallback_json_release, encoding="utf-8")) if a.fallback_json_release else None

    def fallback_params(t):
        """Corrected-grid refit; where it equals the v1.0-grid refit of the same code exactly, the grid change
        does not touch the fallback and the released parameters are used (the released file was written by a
        different code path and differs from the refit at rounding level, <= 1e-12)."""
        p = fb_params[t]
        if fb_v10 is not None and fb_rel is not None and p == fb_v10[t]:
            return fb_rel[t], "released (refit unchanged by the corrected grids)"
        return p, "refit with the corrected grids"
    fb_metrics = pd.read_csv(a.fallback_metrics).set_index("target") if a.fallback_metrics else None

    cards = {}
    for p in sorted(glob.glob(os.path.join(a.release_cards, f"{ds}_*.json"))):
        c = json.load(open(p, encoding="utf-8"))
        if c.get("dataset") == ds:
            cards[c["id"]] = c
    main_cards = {c["target"]: c for c in cards.values() if not c.get("is_fallback")}
    fb_cards = {c["target"]: c for c in cards.values() if c.get("is_fallback")}
    templates = {}
    for c in main_cards.values():
        templates.setdefault(c["selected_family"], c)
    has_t = any("T" in c.get("input_layers", []) for c in main_cards.values())

    out_cards = os.path.join(a.dest, "registry", "cards", "rice")
    out_bundles = os.path.join(a.dest, "models", "rice", "bundles")
    out_refs = os.path.join(a.dest, "models", "rice", "references")
    for d in (out_cards, out_bundles, out_refs):
        os.makedirs(d, exist_ok=True)
    tmpdir = tempfile.mkdtemp()
    staged_refs = {}

    def stage_reference(dep):
        """Reference file of a dependency: the candidate written with the corrected run if it differs
        from the released one in any numeric array, else the released file (the description text of the
        released references was edited at packaging and is kept)."""
        name = os.path.basename(dep["path"])
        if name in staged_refs:
            return staged_refs[name]
        rel = find_release_file(name, dep["sha256"], a.release_bundles)
        cands = [p for p in [os.path.join(a.builder_models, "references", name)]
                 + [os.path.join(d, "references", name) for d in a.lingt_models] if os.path.exists(p)]
        sha = dep["sha256"]
        if cands and not arrays_identical(cands[0], rel, numeric_only=True):
            shutil.copyfile(cands[0], os.path.join(out_refs, name))
            sha = sha256_file(os.path.join(out_refs, name))
        staged_refs[name] = sha
        return sha

    def stage_bundle(card, candidate, ignore=()):
        name = os.path.basename(card["bundle_path"])
        rel = None
        try:
            rel = find_release_file(name, card["bundle_sha256"], a.release_bundles)
        except FileNotFoundError:
            pass
        if rel is not None and arrays_identical(candidate, rel, ignore=ignore):
            return card["bundle_sha256"], False
        shutil.copyfile(candidate, os.path.join(out_bundles, name))
        return sha256_file(os.path.join(out_bundles, name)), True

    def update_dependencies(card, bundle_sha, template=None):
        deps = copy.deepcopy(template["dependencies"] if template is not None else card["dependencies"])
        for dep in deps:
            if "/bundles/" in dep["path"]:
                dep["path"] = card["bundle_path"]
                dep["sha256"] = bundle_sha
            elif "/references/" in dep["path"]:
                dep["sha256"] = stage_reference(dep)
        card["dependencies"] = deps

    def signal(card, pred, y):
        ratio = float(np.std(pred) / np.std(y))
        card["signal_check"]["prediction_sd_over_trait_sd"] = ratio
        card["signal_check"]["checked"] = a.checked
        card["no_predictive_signal"] = bool(ratio < float(card["signal_check"]["threshold"]))
        return ratio

    rows = []
    for t in targets:
        if t not in main_cards:
            continue
        old = main_cards[t]
        card = copy.deepcopy(old)
        ch = changes.loc[t]
        fam_old, fam_new = old["selected_family"], ch.family_v1_1
        assert fam_old == ch.family_v1_0, (t, fam_old, ch.family_v1_0)
        template = None
        if fam_new != fam_old:
            template = templates[fam_new]
            for k in ("model_label", "input_layers"):
                card[k] = copy.deepcopy(template[k])
            if "feature_ids" in template:
                card["feature_ids"] = copy.deepcopy(template["feature_ids"])
            else:
                card.pop("feature_ids", None)
        card["selected_family"] = fam_new
        uses_t = "T" in card["input_layers"]
        card["fallbacks"] = ([{"model_id": f"{card['id']}_G_only", "requires_explicit_selection": True}]
                             if has_t and uses_t and t in fb_params else [])
        cvr, cvg, cf = metrics_from_tables(acc.loc[t], conf.loc[t])
        assert acc.loc[t].final_selected_candidate == fam_new, t
        apply_metrics(card, cvr, cvg, cf)
        y = Y[:, tindex[t]]
        ratio = signal(card, final_pred[t], y)
        if fam_new == "LIN-GT":
            found = [os.path.join(d, f"{ds}__{t}.npz") for d in a.lingt_models
                     if os.path.exists(os.path.join(d, f"{ds}__{t}.npz"))]
            if not found:
                raise SystemExit(f"no LIN-G+T bundle for {t} in {a.lingt_models}")
            cand = found[0]
            cand_source = f"lingt_folder_{[os.path.abspath(d) for d in a.lingt_models].index(os.path.dirname(os.path.abspath(cand)))}"
        else:
            cand, cand_source = os.path.join(a.builder_models, f"{ds}__{t}.npz"), "builder"
        bundle_sha, bundle_changed = stage_bundle(card, cand, ignore=LABEL_ARRAYS if fam_new == "LIN-GT" else ())
        card["bundle_sha256"] = bundle_sha
        update_dependencies(card, bundle_sha, template)
        changed = bool(ch.final_model_changed)
        card["staging"] = dict(grid_config="v1.1", note=(
            "selected again by the nested procedure with the corrected grids"
            + ("; final model changed" if changed else "; final model unchanged")
            + "; metrics and interval recomputed; narrative fields as released"))
        with open(os.path.join(out_cards, f"{card['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2)
        rows.append(dict(card_id=card["id"], target=t, kind="main", status="staged", family_release=fam_old,
                         family_staged=fam_new, final_model_changed=changed, bundle_changed=bundle_changed,
                         candidate_source=cand_source,
                         bundle_sha256_release=old["bundle_sha256"], bundle_sha256_staged=bundle_sha,
                         random_r_release=old["cv_metrics"]["random"]["r"], random_r_staged=cvr["r"],
                         random_R2_release=old["cv_metrics"]["random"]["R2"], random_R2_staged=cvr["R2"],
                         genetic_r_release=old["cv_metrics"]["genetic"]["r"], genetic_r_staged=cvg["r"],
                         genetic_R2_release=old["cv_metrics"]["genetic"]["R2"], genetic_R2_staged=cvg["R2"],
                         q90_release=old["conformal"]["q90"], q90_staged=cf["q90"],
                         coverage_release=old["conformal"]["coverage"], coverage_staged=cf["coverage"],
                         signal_ratio_release=old["signal_check"]["prediction_sd_over_trait_sd"], signal_ratio_staged=ratio,
                         no_signal_release=old["no_predictive_signal"], no_signal_staged=card["no_predictive_signal"]))

        # ---------------------------------------------------------------- genotype-only fallback
        if not has_t:
            continue
        fb_old = fb_cards.get(t)
        if not card["fallbacks"]:
            if fb_old is not None:
                rows.append(dict(card_id=fb_old["id"], target=t, kind="fallback", status="removed (staged family is genotype-only)",
                                 family_release="LIN-G", family_staged=None))
            continue
        fb = copy.deepcopy(fb_old if fb_old is not None else next(iter(fb_cards.values())))
        if fb_old is None:
            fb.update(id=f"{card['id']}_G_only", target=t, fallback_for=card["id"],
                      bundle_path=f"models/rice/bundles/{ds}__{t}_G_only.npz")
        fparams, fsource = fallback_params(t)
        fname, _ = agg.save_model_bundle(tmpdir, ds, f"{t}_G_only", fparams, tindex[t])
        cand = os.path.join(tmpdir, fname)
        fb_sha, fb_changed = stage_bundle(fb, cand)
        fb["bundle_sha256"] = fb_sha
        update_dependencies(fb, fb_sha)
        m = fb_metrics.loc[t]
        fcvr = dict(R2=float(m.fallback_R2_random), R2_lo=float(min(m.fallback_R2_random0, m.fallback_R2_random1)),
                    R2_hi=float(max(m.fallback_R2_random0, m.fallback_R2_random1)), r=float(m.fallback_r_random),
                    r_lo=float(min(m.fallback_r_random0, m.fallback_r_random1)),
                    r_hi=float(max(m.fallback_r_random0, m.fallback_r_random1)),
                    source=card["cv_metrics"]["random"]["source"])
        fcvg = dict(R2=float(m.fallback_R2_relatedness), R2_lo=float(m.fallback_R2_relatedness),
                    R2_hi=float(m.fallback_R2_relatedness), r=float(m.fallback_r_relatedness),
                    source=card["cv_metrics"]["genetic"]["source"])
        fcf = dict(card["conformal"])
        fcf.update(q90=float(m.fallback_q90), coverage=float(m.fallback_coverage), coverage_sd=float(m.fallback_coverage_sd))
        fb["cv_metrics"] = dict(random=fcvr, genetic=fcvg)
        fb["conformal"] = fcf
        with np.load(cand, allow_pickle=False) as bz:
            p = float(bz["beta0"]) + K_G[:, bz["final_train_rows"]] @ bz["alpha"]
        fratio = signal(fb, p, y)
        fb["staging"] = dict(grid_config="v1.1", note=(
            "genotype-only fallback refitted with the corrected grids; cross-validation metrics and interval of "
            "the fallback itself added (the released card had none); the narrative field "
            "interval_unavailable_reason is kept as released and is now out of date"))
        with open(os.path.join(out_cards, f"{fb['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(fb, f, ensure_ascii=False, indent=2)
        rows.append(dict(card_id=fb["id"], target=t, kind="fallback", status="staged" if fb_old is not None else "new",
                         family_release="LIN-G" if fb_old is not None else None, family_staged="LIN-G",
                         final_model_changed=None, bundle_changed=fb_changed, candidate_source=fsource,
                         bundle_sha256_release=fb_old["bundle_sha256"] if fb_old is not None else None,
                         bundle_sha256_staged=fb_sha, random_r_staged=fcvr["r"], random_R2_staged=fcvr["R2"],
                         genetic_r_staged=fcvg["r"], genetic_R2_staged=fcvg["R2"], q90_staged=fcf["q90"],
                         coverage_staged=fcf["coverage"],
                         signal_ratio_release=fb_old["signal_check"]["prediction_sd_over_trait_sd"] if fb_old is not None else None,
                         signal_ratio_staged=fratio,
                         no_signal_release=fb_old["no_predictive_signal"] if fb_old is not None else None,
                         no_signal_staged=fb["no_predictive_signal"]))
    shutil.rmtree(tmpdir, ignore_errors=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.dest, f"{ds}_staging_summary.csv"), index=False)
    print(json.dumps(dict(dataset=ds, n_cards=int((out.status != "removed (staged family is genotype-only)").sum()),
                          n_removed=int(out.status.str.startswith("removed").sum()),
                          n_bundles_staged=int(out.bundle_changed.fillna(False).astype(bool).sum()),
                          n_references_staged=len(os.listdir(out_refs)),
                          n_no_signal=int(out.no_signal_staged.fillna(False).astype(bool).sum()))))


if __name__ == "__main__":
    main()
