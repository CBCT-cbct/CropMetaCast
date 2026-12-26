"""E-R26-1 J-H3 adapter, using the copied R24 ridge primitives unchanged.

Smoke jobs share only label-independent feature preprocessing/eigensystems across
the 50 jointly permuted response matrices. Each response still calls the exact
R24 tune_predict and FastRidge.path, retaining the grid, extension and tie rules.
Checkpoints are one (panel, identical original probe set) group; no scores are
printed by workers. H3-atlas is deliberately outside this adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUT / "scripts_atlas"))
import atlas_models as model
import numpy as np
import pandas as pd

read, write, sha, now = model.read, model.write, model.sha, model.now
_CONTEXT = None


class MeanPredictor:
    """E-R26-1 zero-selected-column fallback, keeping the same tuning API."""
    def __init__(self, n_evaluation):
        self.n_evaluation = n_evaluation

    def path(self, y, fracs):
        return np.full((len(fracs), self.n_evaluation), float(np.mean(y)))


def joint_statistic(real, panels):
    """Rows are random panels, columns are compounds; upper-tail test inclusive."""
    real, panels = np.asarray(real, float), np.asarray(panels, float)
    if panels.ndim != 2 or panels.shape[1] != len(real) or len(panels) < 2:
        raise ValueError("Invalid joint randomisation dimensions")
    if not np.isfinite(real).all() or not np.isfinite(panels).all():
        raise ValueError("Nonfinite J-H3 scores")
    baseline = np.median(panels, axis=0)
    effects = real - baseline
    delta = float(np.median(effects))
    q95 = np.quantile(panels, .95, axis=0)
    wins = int(np.sum(real > q95))
    null_delta, null_wins = [], []
    for r in range(len(panels)):
        other = np.delete(panels, r, axis=0)
        null_delta.append(float(np.median(panels[r] - np.median(other, axis=0))))
        null_wins.append(int(np.sum(panels[r] > np.quantile(other, .95, axis=0))))
    null_delta, null_wins = np.asarray(null_delta), np.asarray(null_wins)
    return dict(delta=delta, p=float((1 + np.sum(null_delta >= delta)) / (1 + len(panels))),
                per_compound_delta=effects, random_median=baseline, random_q95=q95,
                wins=wins, wins_p=float((1 + np.sum(null_wins >= wins)) / (1 + len(panels))),
                null_delta=null_delta, null_wins=null_wins,
                null_quantiles=np.quantile(null_delta, [.025, .5, .95, .975]))


def _groups(tier=1):
    E = np.load(OUT / "setup/expressed_pool.npy")
    expressed = set(E.tolist())
    raw = read(ROOT / f"inputs/pathway_sets_tier{tier}_colidx.json")
    if tier == 1:
        eligible = {r["target"] for r in read(OUT / "setup/jh3_feature_eligibility_counts.json")["targets"]
                    if r["eligible_after_E"]}
    else:
        D = model.load("Rice210")
        states = [model.feature_fit(D, a) for p in D["parts"]["random"]
                  for a, b in p["inner"] + [(p["train"], p["test"])]]
        eligible = {t for t, c in raw.items() if len(c) and
                    min(int(st["keep"][np.intersect1d(c, E)].sum()) for st in states) >= 10}
    by_set = {}
    for t in sorted(eligible):
        cols = tuple(int(c) for c in raw[t] if c in expressed)
        by_set.setdefault(cols, []).append(t)
    return [dict(group=i, cols=list(c), targets=t) for i, (c, t) in enumerate(by_set.items())]


def _phase_paths(phase, tier):
    suffix = "" if tier == 1 else f"_tier{tier}"
    return OUT / f"results/jh3{suffix}/{phase}", OUT / f"audit/jh3_progress_{phase}{suffix}.json"


def _signature(phase, tier, groups):
    paths = [Path(__file__), OUT / "scripts_atlas/atlas_models.py", OUT / "scripts_atlas/atlas_biology.py",
             OUT / "scripts_atlas/atlas_common.py", OUT / "setup/expressed_pool.npy",
             OUT / "setup/panel_permutations.npy", ROOT / f"inputs/pathway_sets_tier{tier}_colidx.json",
             ROOT / "lead_erratum_rice_bio_E1_20261112.md"]
    paths += [OUT / f"setup/Rice210/{p}" for p in ("X.npy", "Y.npy", "metadata.json", "design.json")]
    if phase == "smoke":
        paths.append(OUT / "setup/smoke_row_permutations.npy")
    record = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    payload = dict(phase=phase, tier=tier, groups=groups, hashes=record,
                   tuning="Unchanged atlas_models.tune_predict / FastRidge.path; cached eigensystems")
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return digest, payload


def verify_prerequisites(phase):
    freeze = read(OUT / "freeze_record.json")
    serialized = json.dumps(freeze)
    for p in (OUT / "setup/panel_permutations.npy", OUT / "setup/smoke_row_permutations.npy",
              ROOT / "lead_erratum_rice_bio_E1_20261112.md"):
        if sha(p) not in serialized:
            raise RuntimeError("Required pre-fit hash missing from freeze record: " + str(p))
    if (OUT / "gates/R26_stop.json").exists():
        raise RuntimeError("An unresolved R26 stop gate exists")
    if not (OUT / "gates/R26_stop.json.resolved_E1").exists():
        raise RuntimeError("E1 stop resolution has not been recorded")
    if phase == "primary" and read(OUT / "gates/R26_smoke.json")["status"] != "PASS":
        raise RuntimeError("Smoke S must PASS before primary fits")


def _init_worker(phase, tier):
    global _CONTEXT
    D = model.load("Rice210")
    all_levels, all_states = [], []
    for fold in range(len(D["parts"]["random"])):
        p = model.part_for(D, "random", fold)
        levels = p["inner"] + [(p["train"], p["test"])]
        all_levels.append(levels)
        all_states.append([model.feature_fit(D, a) for a, b in levels])
    n = D["n"]
    permutations = np.load(OUT / "setup/smoke_row_permutations.npy") if phase == "smoke" else np.arange(n)[None, :]
    _CONTEXT = dict(D=D, levels=all_levels, states=all_states, row_permutations=permutations,
                    panels=np.load(OUT / "setup/panel_permutations.npy", mmap_mode="r"),
                    E=np.load(OUT / "setup/expressed_pool.npy"), phase=phase, tier=tier)


def _fit_job(job):
    start = time.monotonic()
    ctx = _CONTEXT
    D, panel, group = ctx["D"], job["panel"], job["group"]
    source_cols = np.asarray(group["cols"], int)
    if panel:
        index = np.searchsorted(ctx["E"], source_cols)
        assert np.array_equal(ctx["E"][index], source_cols)
        cols = np.asarray(ctx["panels"][panel - 1, index], int)
    else:
        cols = source_cols
    targets = group["targets"]
    ys = [np.asarray(D["Y"][:, D["targets"].index(t)], float) for t in targets]
    perms = ctx["row_permutations"]
    prediction = np.full((len(perms), len(targets), D["n"]), np.nan)
    selected = []
    for fold, (levels, states) in enumerate(zip(ctx["levels"], ctx["states"])):
        prepared, caches, sizes = [], [], []
        for (a, b), st in zip(levels, states):
            keep_cols = cols[st["keep"][cols]]
            sizes.append(len(keep_cols))
            prepared.append((model.feature_matrix(D, a, st, keep_cols),
                             model.feature_matrix(D, b, st, keep_cols)))
            caches.append({})
        selected.append(sizes)
        def factory(li, mask):
            key = np.asarray(mask, bool).tobytes()
            if key not in caches[li]:
                xa, xb = prepared[li]
                caches[li][key] = model.FastRidge(xa, xb, mask) if xa.shape[1] else MeanPredictor(len(xb))
            return caches[li][key]
        for s, permutation in enumerate(perms):
            for j, y_original in enumerate(ys):
                y = y_original[permutation]
                def lf(a, b):
                    return y[a], y[b]
                result = model.tune_predict(D, levels, lf, factory)
                prediction[s, j, levels[-1][1]] = result["pred"]
    if not np.isfinite(prediction).all():
        raise RuntimeError("Incomplete J-H3 predictions")
    truth = np.asarray([[y[p] for y in ys] for p in perms])
    variance = np.sum((truth - truth.mean(axis=2, keepdims=True)) ** 2, axis=2)
    r2 = 1 - np.sum((prediction - truth) ** 2, axis=2) / variance
    dest = Path(job["destination"])
    temporary = dest.with_suffix(".partial.npz")
    np.savez_compressed(temporary, prediction=prediction, r2=r2, targets=np.asarray(targets),
                        panel=panel, source_cols=source_cols, mapped_cols=cols,
                        training_sizes=np.asarray(selected), signature=np.asarray(job["signature"]))
    temporary.replace(dest)
    record = dict(panel=panel, group=group["group"], targets=len(targets),
                  outer_prediction_fits=len(targets) * len(perms) * len(ctx["levels"]),
                  elapsed_seconds=time.monotonic() - start, completed_at=now(), pid=os.getpid())
    write(dest.with_suffix(".json"), record)
    return record


def _checkpoint_valid(path, signature):
    if not path.exists():
        return False
    with np.load(path) as z:
        if str(z["signature"]) != signature:
            raise RuntimeError("Checkpoint belongs to a different locked implementation: " + str(path))
        return True


def _run_queue(path):
    """Persistent child, with files as the sole interprocess transport.

    Windows sandbox policy denies multiprocessing's named pipes. Each child
    initializes the immutable matrices/states once, then completes its queue.
    """
    queue = read(path)
    progress_path = Path(queue["progress_path"])
    record = dict(status="INITIALIZING", pid=os.getpid(), completed_jobs=0,
                  completed_outer_prediction_fits=0, elapsed_seconds=0., started_at=now())
    write(progress_path, record)
    start = time.monotonic()
    try:
        _init_worker(queue["phase"], queue["tier"])
        for job in queue["jobs"]:
            if _checkpoint_valid(Path(job["destination"]), job["signature"]):
                result = read(Path(job["destination"]).with_suffix(".json"))
            else:
                result = _fit_job(job)
            record.update(status="RUNNING", completed_jobs=record["completed_jobs"] + 1,
                          completed_outer_prediction_fits=record["completed_outer_prediction_fits"] + result["outer_prediction_fits"],
                          elapsed_seconds=time.monotonic() - start, updated_at=now(),
                          last_completed_panel=result["panel"], last_completed_group=result["group"])
            write(progress_path, record)
        record.update(status="COMPLETE", updated_at=now(), elapsed_seconds=time.monotonic() - start)
        write(progress_path, record)
        return record
    except BaseException as exc:
        record.update(status="ENGINEERING_ERROR", error=repr(exc), traceback=traceback.format_exc(),
                      updated_at=now(), elapsed_seconds=time.monotonic() - start)
        write(progress_path, record)
        raise


def run_phase(phase, workers=4, tier=1, max_new_jobs=None):
    """Resume all requested panels. Use max_new_jobs for a measured pilot only."""
    if phase not in ("smoke", "primary") or not 1 <= workers <= 4:
        raise ValueError("Use smoke/primary and 1..4 conservative workers")
    verify_prerequisites(phase)
    groups = _groups(tier)
    signature, provenance = _signature(phase, tier, groups)
    folder, progress_path = _phase_paths(phase, tier)
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "provenance.json", dict(signature=signature, **provenance))
    panels, datasets = (21, 50) if phase == "smoke" else (201, 1)
    all_jobs = [dict(panel=r, group=g, signature=signature,
                     destination=str(folder / f"panel_{r:03d}_group_{g['group']:03d}.npz"))
                for r in range(panels) for g in groups]
    total_fits = panels * datasets * sum(len(g["targets"]) for g in groups) * 5
    completed = [j for j in all_jobs if _checkpoint_valid(Path(j["destination"]), signature)]
    remaining = [j for j in all_jobs if j not in completed]
    if max_new_jobs is not None:
        remaining = remaining[:max_new_jobs]
    initial_done = sum(len(j["group"]["targets"]) * datasets * 5 for j in completed)
    done_fits, processed_jobs, runtime_estimate = initial_done, 0, None
    start = time.monotonic()
    record = dict(status="RUNNING", phase=phase, tier=tier, signature=signature,
                  started_at=now(), worker_processes=workers, blas_threads=1,
                  per_process_memory_cap_gb=3, maximum_controller_plus_workers_memory_gb=3 * (workers + 1),
                  total_jobs=len(all_jobs), completed_jobs=len(completed),
                  total_outer_prediction_fits=total_fits, completed_outer_prediction_fits=done_fits,
                  fit_counter_definition="One compound, response dataset and panel in one outer fold; inner grid candidates excluded.",
                  resume_command=f'python out/scripts/rice_bio_jh3.py {phase} --workers {workers} --tier {tier}')
    write(progress_path, record)
    if remaining:
        run_id = f"{phase}_tier{tier}_{os.getpid()}_{time.time_ns()}"
        queue_folder = OUT / "tmp/jh3_queues" / run_id
        queue_folder.mkdir(parents=True, exist_ok=True)
        children = []
        try:
            assignments = [[] for _ in range(min(workers, len(remaining)))]
            loads = [0 for _ in assignments]
            for job in remaining:
                slot = min(range(len(loads)), key=lambda i: loads[i])
                assignments[slot].append(job)
                loads[slot] += len(job["group"]["targets"])
            for worker in range(len(assignments)):
                queue_path = queue_folder / f"worker_{worker}.json"
                child_progress = queue_folder / f"worker_{worker}_progress.json"
                # Greedy balancing of response work prevents the three-target
                # shared sets from creating uneven persistent worker queues.
                write(queue_path, dict(phase=phase, tier=tier, jobs=assignments[worker],
                                       progress_path=str(child_progress)))
                logfile = (queue_folder / f"worker_{worker}.log").open("wb")
                try:
                    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker",
                                              "--queue", str(queue_path)], cwd=str(ROOT),
                        stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                finally:
                    logfile.close()
                children.append((child, child_progress))
            record.update(worker_transport="subprocess persistent queues; JSON progress and file logs; no named pipes",
                          worker_queue_folder=str(queue_folder))
            while True:
                states = [read(path) if path.exists() else {} for child, path in children]
                for (child, path), state in zip(children, states):
                    returncode = child.poll()
                    if returncode not in (None, 0) or state.get("status") == "ENGINEERING_ERROR":
                        raise RuntimeError(f"J-H3 child failed; inspect {path}; exit={returncode}; {state.get('error', '')}")
                processed_jobs = sum(state.get("completed_jobs", 0) for state in states)
                new_fits = sum(state.get("completed_outer_prediction_fits", 0) for state in states)
                done_fits = initial_done + new_fits
                elapsed = time.monotonic() - start
                if runtime_estimate is None and new_fits >= .05 * total_fits:
                    runtime_estimate = dict(at_fraction_completed=done_fits / total_fits,
                        newly_completed_fits=new_fits, elapsed_seconds=elapsed,
                        projected_total_seconds=elapsed * total_fits / new_fits,
                        projected_over_10_hours=elapsed * total_fits / new_fits > 36000,
                        measured_at=now(), workers=workers)
                    write(OUT / f"audit/jh3_runtime_estimate_{phase}_tier{tier}.json", runtime_estimate)
                record.update(updated_at=now(), elapsed_seconds=elapsed,
                              completed_jobs=len(completed) + processed_jobs,
                              completed_outer_prediction_fits=done_fits,
                              live_worker_pids=sorted(child.pid for child, path in children if child.poll() is None),
                              runtime_estimate_after_5_percent=runtime_estimate)
                write(progress_path, record)
                if all(child.poll() is not None for child, path in children):
                    if processed_jobs != len(remaining):
                        raise RuntimeError("Children exited without completing every assigned checkpoint")
                    break
                time.sleep(5)
        except BaseException as exc:
            record.update(status="ENGINEERING_ERROR", error=repr(exc), updated_at=now())
            write(progress_path, record)
            raise
        finally:
            for child, path in children:
                if child.poll() is None:
                    child.terminate()
            for child, path in children:
                child.wait()
    complete = len(completed) + processed_jobs == len(all_jobs)
    record.update(status="COMPLETE" if complete else "CHECKPOINTED", updated_at=now(),
                  completed_jobs=len(completed) + processed_jobs, completed_outer_prediction_fits=done_fits,
                  elapsed_seconds=time.monotonic() - start, live_worker_pids=[])
    write(progress_path, record)
    if complete:
        summarize(phase, tier, groups=groups, signature=signature)
    return record


def summarize(phase, tier=1, groups=None, signature=None):
    groups = _groups(tier) if groups is None else groups
    signature = _signature(phase, tier, groups)[0] if signature is None else signature
    targets = sorted(t for g in groups for t in g["targets"])
    index = {t: j for j, t in enumerate(targets)}
    panel_count, dataset_count = (21, 50) if phase == "smoke" else (201, 1)
    folder, _ = _phase_paths(phase, tier)
    r2 = np.full((dataset_count, panel_count, len(targets)), np.nan)
    for panel in range(panel_count):
        for g in groups:
            path = folder / f"panel_{panel:03d}_group_{g['group']:03d}.npz"
            if not _checkpoint_valid(path, signature):
                raise RuntimeError("Missing J-H3 checkpoint: " + str(path))
            with np.load(path) as z:
                r2[:, panel, [index[t] for t in z["targets"]]] = z["r2"]
    if not np.isfinite(r2).all():
        raise RuntimeError("Nonfinite consolidated R2")
    np.savez_compressed(folder / "scores.npz", r2=r2, targets=np.asarray(targets), signature=signature)
    statistics = [joint_statistic(x[0], x[1:]) for x in r2]
    suffix = "" if tier == 1 else f"_tier{tier}"
    if phase == "smoke":
        pvalues = [x["p"] for x in statistics]
        write(OUT / f"gates/R26_smoke_jh3{suffix}.json", dict(
            status="PASS" if sum(p < .05 for p in pvalues) < 11 else "FAIL",
            completed_at=now(), permuted_datasets=dataset_count, random_panels=20,
            pvalue_denominator=21, p_values=pvalues,
            count_p_lt_0_05=sum(p < .05 for p in pvalues), stop_count=11,
            role="Software check only, not a calibration claim", signature=signature))
        return statistics
    stat = statistics[0]
    D = model.load("Rice210")
    mapping = pd.read_csv(ROOT / "inputs/compound_kegg_map.csv").set_index("target")
    rows = []
    for j, t in enumerate(targets):
        rows.append(dict(dataset="Rice210", compound_id=t, compound=D["compounds"][D["targets"].index(t)],
                         pathway_R2=float(r2[0, 0, j]), random_R2_median=float(stat["random_median"][j]),
                         random_R2_q95=float(stat["random_q95"][j]), Delta_c=float(stat["per_compound_delta"][j]),
                         exceeds_random_q95=bool(r2[0, 0, j] > stat["random_q95"][j]),
                         kegg_cids=str(mapping.loc[t, f"kegg_cids_tier{tier}"])))
    pd.DataFrame(rows).to_csv(OUT / f"tables/jh3_rice{suffix}.csv", index=False)
    pd.DataFrame(dict(replicate=np.arange(1, panel_count), Delta_null=stat["null_delta"],
                      wins_null=stat["null_wins"])).to_csv(OUT / f"tables/jh3_null{suffix}.csv", index=False)
    unique = np.asarray([len(str(mapping.loc[t, f"kegg_cids_tier{tier}"]).split(";")) == 1 for t in targets])
    sensitivity = joint_statistic(r2[0, 0, unique], r2[0, 1:, :][:, unique]) if unique.any() else None
    write(OUT / f"tables/jh3_summary{suffix}.json", dict(completed_at=now(), targets=len(targets),
          random_panels=panel_count - 1, statistic=stat, single_cid_sensitivity=sensitivity,
          single_cid_targets=int(unique.sum()), signature=signature,
          inference="Primary Holm-family member" if tier == 1 else "Descriptive only"))
    return stat


def synthetic_check():
    """Numerical checks use generated arrays only, never the Rice210 matrices."""
    rng = np.random.default_rng(78239)
    n, q = 40, 25
    X, Y = rng.normal(size=(n, q)), rng.normal(size=(n, 4))
    X[:, 2] = 0
    X[::7, 3] = np.nan
    tr, te = np.arange(30), np.arange(30, 40)
    inner = [(np.setdiff1d(tr, v), v) for v in np.array_split(tr, 3)]
    levels = inner + [(tr, te)]
    D = dict(name="Rice210", X=X, Y=Y, x_kind="array")
    states = [model.feature_fit(D, a) for a, b in levels]
    checks = []
    max_error, selections_equal = 0., True
    for cols in (np.arange(8), np.arange(q)):
        prepared = [(model.feature_matrix(D, a, s, cols[s["keep"][cols]]),
                     model.feature_matrix(D, b, s, cols[s["keep"][cols]]))
                    for (a, b), s in zip(levels, states)]
        caches = [{} for _ in levels]
        def cached(li, mask):
            key = mask.tobytes()
            if key not in caches[li]:
                caches[li][key] = model.FastRidge(*prepared[li], mask)
            return caches[li][key]
        def fresh(li, mask):
            return model.FastRidge(*prepared[li], mask)
        for j in range(Y.shape[1]):
            y = Y[:, j].copy()
            if j == 3:
                y[[1, 8, 31]] = np.nan
            lf = lambda a, b: (y[a], y[b])
            ref, got = model.tune_predict(D, levels, lf, fresh), model.tune_predict(D, levels, lf, cached)
            max_error = max(max_error, float(np.max(np.abs(ref["pred"] - got["pred"]))))
            selections_equal &= ref["info"] == got["info"]
    checks.append(dict(check="cached unchanged ridge equals fresh unchanged ridge; dual/primal/missing masks",
                       passed=max_error <= 1e-12 and selections_equal, max_abs_error=max_error,
                       tuning_information_exactly_equal=selections_equal))
    y = Y[:, 0]
    zero = model.tune_predict(D, levels, lambda a, b: (y[a], y[b]),
                             lambda li, mask: MeanPredictor(len(levels[li][1])))
    checks.append(dict(check="zero-column prediction is outer training mean",
                       passed=bool(np.array_equal(zero["pred"], np.full(len(te), y[tr].mean())))))
    panels = np.array([[0., 2.], [1., 1.], [2., 0.]])
    stat = joint_statistic(np.array([1., 1.]), panels)
    manual = [np.median(panels[r] - np.median(np.delete(panels, r, 0), 0)) for r in range(3)]
    checks.append(dict(check="joint statistic leave-one-replicate-out and inclusive upper tail",
                       passed=bool(np.array_equal(stat["null_delta"], manual) and stat["p"] == 1.)))
    report = dict(status="PASS" if all(c["passed"] for c in checks) else "FAIL", completed_at=now(),
                  synthetic_only=True, real_fits=0, real_correlations=0, checks=checks,
                  unchanged_atlas_model_sha256=sha(OUT / "scripts_atlas/atlas_models.py"))
    write(OUT / "audit/jh3_synthetic_validation.json", report)
    if report["status"] != "PASS":
        raise RuntimeError("J-H3 synthetic validation failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("synthetic", "smoke", "primary", "summary-smoke", "summary-primary", "worker"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tier", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-new-jobs", type=int)
    parser.add_argument("--queue", type=Path)
    args = parser.parse_args()
    if args.phase == "worker":
        if args.queue is None:
            parser.error("worker requires --queue")
        result = _run_queue(args.queue)
    elif args.phase == "synthetic":
        result = synthetic_check()
    elif args.phase.startswith("summary-"):
        summarize(args.phase.split("-", 1)[1], args.tier)
        result = dict(status="SUMMARY_COMPLETE")
    else:
        result = run_phase(args.phase, args.workers, args.tier, args.max_new_jobs)
    print(json.dumps(model.clean(result), ensure_ascii=False))


if __name__ == "__main__":
    main()
