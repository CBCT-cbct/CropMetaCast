"""Fixed GS2 association contrasts and shared-permutation smoke check.

Invoke with the R24 maize-ml interpreter. Actual-data commands are guarded by
the upstream checkpoints; ``synthetic`` never reads X or Y. This module does
not edit global status, deviations, or the combined primary family.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.fft import rfft, irfft
from threadpoolctl import threadpool_limits

threadpool_limits(1)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
CLASSES = ["phenylpropanoid", "amino_acid", "lipid", "nucleotide", "vitamin", "terpenoid"]
SEED = 20261126


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def dependency_hashes(extra=()):
    paths = [OUT / "setup/Rice210" / name for name in ("X.npy", "Y.npy", "metadata.json")]
    paths += [ROOT / "inputs" / name for name in (
        "probe_gene_map.csv", "compound_function_classes.csv", "function_sets.json",
        "go_bp_sets_all_evidence.json", "go_bp_sets_no_IEA.json")]
    paths += [ROOT / "protocol_rice_bio_v1.md", ROOT / "lead_erratum_rice_bio_E1_20261112.md"]
    paths += [Path(p) for p in extra]
    def label(path):
        path = path.resolve()
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)
    return {label(p): sha(p) for p in paths}


def require_freeze():
    assert read(OUT / "step0.json")["status"] == "PASS", "Step 0 required"
    assert not (OUT / "gates/R26_stop.json").exists(), "Unresolved stop gate"
    assert (OUT / "gates/R26_stop.json.resolved_E1").exists(), "E1 resolution required"
    assert sha(ROOT / "lead_erratum_rice_bio_E1_20261112.md") == sha(
        OUT / "reference/lead_erratum_rice_bio_E1_20261112.md"), "E1 copy differs"


def standardize(a):
    a = np.asarray(a, dtype=np.float64)
    assert np.isfinite(a).all(), "Nonfinite Pearson inputs not permitted by step-0 definition"
    centered = a - a.mean(axis=0)
    norms = np.sqrt(np.einsum("ij,ij->j", centered, centered))
    assert np.all(norms > 0), "Undefined Pearson score requires a definition gate"
    return centered / norms


def abs_pearson(x, y):
    return np.clip(np.abs(standardize(x).T @ standardize(y)), 0.0, 1.0)


def pairing_test(a):
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    assert a.shape == (n, n) and n >= 2 and np.isfinite(a).all()
    permutations = np.asarray(list(itertools.permutations(range(n))), dtype=int)
    diagonal_sum = a[np.arange(n)[None, :], permutations].sum(axis=1)
    values = diagonal_sum / n - (a.sum() - diagonal_sum) / (n * (n - 1))
    observed = float(values[0])  # itertools emits the identity first; exact inclusion.
    count = int(np.count_nonzero(values >= observed))
    return dict(D_bal=observed, p_exact=count / len(values), upper_tail_count=count,
                pairings=len(values), null_quantiles=dict(zip(
                    ["q025", "q50", "q95", "q975"], map(float, np.quantile(values, [.025, .5, .95, .975]))))), values, permutations


def mapping(metadata):
    """Deduplicate (probe,RAP); one probe may contribute to multiple genes."""
    pm = pd.read_csv(ROOT / "inputs/probe_gene_map.csv", dtype=str).fillna("")
    full = pm[pm.rap.ne("")].drop_duplicates(["probe", "rap"])
    distinct = full.groupby("probe").rap.nunique()
    coord = full[full.chr.ne("") & full.start.ne("") & full.end.ne("")].copy()
    coord["chromosome"] = pd.to_numeric(coord.chr, errors="raise").astype(int)
    for name in ("start", "end"):
        coord[name] = pd.to_numeric(coord[name], errors="raise").astype(int)
    check = coord.groupby("rap")[["chromosome", "start", "end"]].nunique()
    assert check.to_numpy().max() == 1, "Inconsistent coordinates for RAP gene"
    genes = coord.drop_duplicates("rap")[["rap", "chromosome", "start", "end"]].sort_values(
        ["chromosome", "start", "end", "rap"]).reset_index(drop=True)
    gene_index = {x: i for i, x in enumerate(genes.rap)}
    probe_index = {x: i for i, x in enumerate(metadata["gene_names"])}
    assert set(coord.probe) <= set(probe_index), "Mapped probe missing from X"
    cols = np.asarray(sorted({probe_index[p] for p in coord.probe}), dtype=int)
    selected = {metadata["gene_names"][col]: i for i, col in enumerate(cols)}
    p = np.asarray([selected[x] for x in coord.probe], dtype=int)
    g = np.asarray([gene_index[x] for x in coord.rap], dtype=int)
    unique = np.asarray([distinct[x] == 1 for x in coord.probe])
    def aggregation(keep):
        rows, columns = p[keep], g[keep]
        counts = np.bincount(columns, minlength=len(genes))
        weights = 1.0 / counts[columns]
        mat = sparse.csr_matrix((weights, (columns, rows)), shape=(len(genes), len(cols)))
        return mat, counts > 0
    all_map, _ = aggregation(np.ones(len(p), dtype=bool))
    unique_map, unique_genes = aggregation(unique)
    return genes, cols, all_map, unique_map, unique_genes


def membership(genes, sets, names):
    idx = {x: i for i, x in enumerate(genes)}
    rows, columns, values = [], [], []
    sizes = []
    for j, name in enumerate(names):
        members = sorted({idx[x] for x in sets[name] if x in idx})
        assert members, f"Empty fixed function set: {name}"
        sizes.append(len(members))
        rows.extend(members)
        columns.extend([j] * len(members))
        values.extend([1.0 / len(members)] * len(members))
    return sparse.csc_matrix((values, (rows, columns)), shape=(len(genes), len(names))), sizes


def class_matrix(scores, targets, classes, member, names=CLASSES):
    t_index = {t: j for j, t in enumerate(targets)}
    class_scores = np.column_stack([
        scores[:, [t_index[x] for x in classes.loc[classes.function_class.eq(c), "target"]]].mean(axis=1)
        for c in names])
    a = np.asarray(member.T @ class_scores).T - class_scores.mean(axis=0)[:, None]
    return a, class_scores


def load_data(class_only=False):
    md = read(OUT / "setup/Rice210/metadata.json")
    fc = pd.read_csv(ROOT / "inputs/compound_function_classes.csv").fillna("")
    fsets = read(ROOT / "inputs/function_sets.json")
    genes, cols, all_map, unique_map, unique_genes = mapping(md)
    indices = np.arange(len(md["targets"]))
    if class_only:
        selected = set(fc.loc[fc.function_class.ne(""), "target"])
        indices = np.asarray([j for j, t in enumerate(md["targets"]) if t in selected])
    x = np.load(OUT / "setup/Rice210/X.npy", mmap_mode="r")[:, cols]
    y = np.load(OUT / "setup/Rice210/Y.npy", mmap_mode="r")[:, indices]
    return dict(md=md, classes=fc, fsets=fsets, genes=genes, cols=cols,
                all_map=all_map, unique_map=unique_map, unique_genes=unique_genes,
                targets=np.asarray(md["targets"])[indices], x=x, y=y)


def smoke(permutation_path):
    require_freeze()
    hashes = dependency_hashes([permutation_path])
    permutations = np.load(permutation_path)
    assert permutations.shape == (50, 210)
    assert all(np.array_equal(np.sort(x), np.arange(210)) for x in permutations)
    expected = np.random.Generator(np.random.PCG64(SEED))
    assert np.array_equal(permutations, np.stack([expected.permutation(210) for _ in range(50)])), "E1 stream differs"
    d = load_data(class_only=True)
    member, sizes = membership(d["genes"].rap, d["fsets"]["genes"], CLASSES)
    zx, zy = standardize(d["x"]), standardize(d["y"])
    rows = []
    for r, permutation in enumerate(permutations, start=1):
        checkpoint = OUT / f"checkpoints/gs2_smoke/replicate_{r:03d}.json"
        if checkpoint.exists():
            item = read(checkpoint)
            assert item["input_hashes"] == hashes, "Smoke checkpoint input mismatch"
        else:
            probe_scores = np.clip(np.abs(zx.T @ zy[permutation]), 0, 1)
            scores = d["all_map"] @ probe_scores
            a, _ = class_matrix(scores, d["targets"], d["classes"], member)
            item, _, _ = pairing_test(a)
            item.update(replicate=r, input_hashes=hashes, completed_at=now())
            write(checkpoint, item)
        rows.append(item)
        print(json.dumps(dict(command="smoke", completed=r, total=50)), flush=True)
    count = sum(x["p_exact"] < .05 for x in rows)
    result = dict(status="PASS" if count < 11 else "FAIL", test="GS2", datasets=50,
                  significant_strict_p_below_005=count, stop_at=11, pairings_per_dataset=720,
                  shared_row_permutations=str(Path(permutation_path).relative_to(ROOT)),
                  input_hashes=hashes, classes=CLASSES, function_set_sizes=sizes,
                  p_values=[x["p_exact"] for x in rows], completed_at=now(),
                  claim="Software smoke check only; no calibration claim")
    write(OUT / "gates/gs2_smoke.json", result)
    print(json.dumps(result), flush=True)


def primary():
    require_freeze()
    assert read(OUT / "gates/R26_smoke.json")["status"] == "PASS", "Combined smoke S must pass first"
    hashes = dependency_hashes()
    result_path = OUT / "tables/gs2_summary.json"
    if result_path.exists():
        result = read(result_path)
        assert result["input_hashes"] == hashes, "Primary checkpoint input mismatch"
        print(json.dumps(dict(status="ALREADY_COMPLETE", summary=str(result_path.relative_to(ROOT)))))
        return
    d = load_data()
    probe_scores = abs_pearson(d["x"], d["y"])
    scores = np.asarray(d["all_map"] @ probe_scores)
    save_npz(OUT / "checkpoints/gs2_gene_scores.npz", scores=scores,
             genes=d["genes"].rap.to_numpy(dtype=str), targets=d["targets"],
             chromosome=d["genes"].chromosome.to_numpy(), start=d["genes"].start.to_numpy(),
             end=d["genes"].end.to_numpy(), input_hashes=np.asarray(json.dumps(hashes)))
    member, sizes = membership(d["genes"].rap, d["fsets"]["genes"], CLASSES)
    a, class_scores = class_matrix(scores, d["targets"], d["classes"], member)
    result, values, permutations = pairing_test(a)
    (OUT / "tables").mkdir(exist_ok=True)
    pd.DataFrame(a, index=pd.Index(CLASSES, name="chemical_class"), columns=CLASSES).to_csv(OUT / "tables/gs2_matrix_A.csv")
    null = pd.DataFrame(permutations, columns=[f"class_{c}_function_column" for c in CLASSES])
    null["D_bal"] = values
    null["identity"] = np.arange(len(null)) == 0
    null.to_csv(OUT / "tables/gs2_pairing_null.csv", index=False)
    per_class = pd.DataFrame(dict(function_class=CLASSES,
        targets=[int(d["classes"].function_class.eq(c).sum()) for c in CLASSES], function_genes=sizes,
        diagonal=np.diag(a), row_mean=a.mean(axis=1), diagonal_minus_row_mean=np.diag(a)-a.mean(axis=1)))
    per_class.to_csv(OUT / "tables/gs2_per_class.csv", index=False)
    sensitivity = {}
    no_iea = read(ROOT / "inputs/go_bp_sets_no_IEA.json")
    no_sets = {c: sorted(set().union(*(set(no_iea.get(term, [])) for term in d["fsets"]["terms"][c]))) for c in CLASSES}
    no_member, no_sizes = membership(d["genes"].rap, no_sets, CLASSES)
    no_a, _ = class_matrix(scores, d["targets"], d["classes"], no_member)
    sensitivity["no_IEA"] = pairing_test(no_a)[0] | dict(function_genes=no_sizes)
    pd.DataFrame(no_a, index=pd.Index(CLASSES, name="chemical_class"), columns=CLASSES).to_csv(OUT / "tables/gs2_matrix_no_IEA.csv")
    unique_scores = np.asarray(d["unique_map"] @ probe_scores)[d["unique_genes"]]
    unique_names = d["genes"].loc[d["unique_genes"], "rap"]
    unique_member, unique_sizes = membership(unique_names, d["fsets"]["genes"], CLASSES)
    unique_a, _ = class_matrix(unique_scores, d["targets"], d["classes"], unique_member)
    sensitivity["unique_probe"] = pairing_test(unique_a)[0] | dict(background_genes=len(unique_names), function_genes=unique_sizes)
    pd.DataFrame(unique_a, index=pd.Index(CLASSES, name="chemical_class"), columns=CLASSES).to_csv(OUT / "tables/gs2_matrix_unique_probe.csv")
    sensitivity["without_phenylpropanoid"] = pairing_test(a[1:, 1:])[0]
    offsets = np.random.Generator(np.random.PCG64(SEED)).integers(500, len(scores)-500+1, size=1000)
    position_values = np.empty(1000)
    # The same offset shifts all six set-membership vectors jointly.
    member_dense = member.toarray()
    for j, offset in enumerate(offsets):
        shifted_a = class_scores.T @ np.roll(member_dense, int(offset), axis=0) - class_scores.mean(axis=0)[:, None]
        diag = np.trace(shifted_a)
        n = len(CLASSES)
        position_values[j] = diag/n - (shifted_a.sum()-diag)/(n*(n-1))
    position_p = float((1 + np.count_nonzero(position_values >= result["D_bal"])) / 1001)
    pd.DataFrame(dict(replicate=np.arange(1,1001), offset=offsets, D_bal=position_values)).to_csv(OUT / "tables/gs2_genome_position_null.csv", index=False)
    sensitivity["genome_position"] = dict(D_bal=result["D_bal"], p_empirical=position_p, replicates=1000,
        seed=SEED, offset_minimum=500, offset_maximum_inclusive=len(scores)-500,
        upper_tail_count=int(np.count_nonzero(position_values >= result["D_bal"])),
        null_quantiles=dict(zip(["q025", "q50", "q95", "q975"], map(float,np.quantile(position_values,[.025,.5,.95,.975])))))
    result.update(test="GS2", status="COMPLETE", classes=CLASSES,
        target_counts=dict(zip(CLASSES, map(int, per_class.targets))),
        background_genes=len(scores), coordinate_probes=len(d["cols"]), function_genes=dict(zip(CLASSES,sizes)),
        per_class_diagonal_minus_row_mean=dict(zip(CLASSES,map(float,np.diag(a)-a.mean(axis=1)))),
        sensitivities=sensitivity, input_hashes=hashes, completed_at=now(),
        association_claim="Absolute Pearson association; no prediction or causal interpretation",
        class_pairing_null="All 720 class/function pairings; identity included; primary null preserves scores and overlap")
    write(result_path, result)
    print(json.dumps(result), flush=True)


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    q_sorted = np.minimum.accumulate((p[order] * len(p) / np.arange(1,len(p)+1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(q_sorted,1)
    return q


def fft_shift_means(scores, member):
    """All shifts of scores, matching np.roll(scores,+offset), per set."""
    n = len(scores)
    cross = irfft(np.conjugate(rfft(member.T, axis=1)) * rfft(scores)[None,:], n=n, axis=1)
    return cross[:, (-np.arange(n)) % n]


def descriptive(r2_path=None):
    require_freeze()
    assert (OUT / "tables/primary_family.csv").exists(), "Primary Holm family must be written first"
    result = read(OUT / "tables/gs2_summary.json")
    hashes = dependency_hashes([] if r2_path is None else [r2_path])
    cache = np.load(OUT / "checkpoints/gs2_gene_scores.npz", allow_pickle=False)
    assert json.loads(str(cache["input_hashes"])) == result["input_hashes"]
    scores, genes, targets = cache["scores"], cache["genes"], cache["targets"]
    fc = pd.read_csv(ROOT / "inputs/compound_function_classes.csv").fillna("")
    named = fc[fc.name.ne("")].set_index("target")
    named_targets = [t for t in targets if t in named.index]
    go = read(ROOT / "inputs/go_bp_sets_all_evidence.json")
    terms = sorted(go)
    member, sizes = membership(genes, go, terms)
    assert len(terms) == 1197
    # Freeze each target's offsets before its score is processed.
    rng = np.random.Generator(np.random.PCG64(SEED))
    offsets = np.stack([rng.integers(500,len(genes)-500+1,size=1000) for _ in named_targets])
    offset_path = OUT / "setup/gs2_go_offsets.npz"
    if offset_path.exists():
        existing = np.load(offset_path, allow_pickle=False)
        assert np.array_equal(existing["offsets"],offsets) and np.array_equal(existing["targets"],named_targets)
    else:
        save_npz(offset_path, offsets=offsets, targets=np.asarray(named_targets))
    hashes[str(offset_path.relative_to(ROOT))] = sha(offset_path)
    r2 = {}
    if r2_path is not None:
        frame = pd.read_csv(r2_path)
        if "dataset" in frame:
            frame = frame[frame.dataset.eq("Rice210")]
        if "partition" in frame:
            frame = frame[frame.partition.eq("random")]
        tcol = next(x for x in ("compound_id","target","target_id") if x in frame)
        rcol = next(x for x in ("R2_T","r2_T","r2_t") if x in frame)
        r2 = dict(zip(frame[tcol],frame[rcol]))
    dense_member = member.toarray()
    target_index = {t:j for j,t in enumerate(targets)}
    frames = []
    for i, target in enumerate(named_targets):
        checkpoint = OUT / f"checkpoints/gs2_go/{target}.csv.gz"
        meta_path = OUT / f"checkpoints/gs2_go/{target}.json"
        if checkpoint.exists() and meta_path.exists():
            assert read(meta_path)["input_hashes"] == hashes, "Descriptive GO checkpoint input mismatch"
            frame = pd.read_csv(checkpoint)
        else:
            score = scores[:,target_index[target]]
            observed = np.asarray(member.T @ score)
            # Bound temporary FFT memory by processing 64 sets at a time.
            null_mean, null_sd, count = [], [], []
            for start in range(0,len(terms),64):
                all_means = fft_shift_means(score,dense_member[:,start:start+64])
                shifted = all_means[:,offsets[i]]
                null_mean.extend(shifted.mean(axis=1))
                null_sd.extend(shifted.std(axis=1,ddof=1))
                count.extend((shifted >= observed[start:start+64,None]).sum(axis=1))
            null_mean, null_sd = np.asarray(null_mean), np.asarray(null_sd)
            p = (1+np.asarray(count))/1001
            z = np.divide(observed-null_mean,null_sd,out=np.full(len(terms),np.nan),where=null_sd>0)
            feature = named.loc[target]
            r2val = r2.get(target,np.nan)
            stratum = "not_available" if not np.isfinite(r2val) else "<0.05" if r2val<.05 else "0.05-0.2" if r2val<.2 else ">=0.2"
            frame = pd.DataFrame(dict(target=target,feature_id=feature.feature_id,name=feature["name"],
                function_class=feature.function_class,go_term=terms,set_genes=sizes,
                gene_score_mean=observed,association=observed-score.mean(),null_mean=null_mean,
                null_sd=null_sd,z=z,p_empirical=p,q_BH_within_target=bh(p),R2_T=r2val,R2_T_stratum=stratum))
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            frame.to_csv(checkpoint,index=False,compression="gzip")
            write(meta_path,dict(input_hashes=hashes,completed_at=now()))
        frames.append(frame)
        print(json.dumps(dict(command="descriptive",completed=i+1,total=len(named_targets))),flush=True)
    all_rows = pd.concat(frames,ignore_index=True)
    all_rows.to_csv(OUT / "tables/gs2_go_all.csv.gz",index=False,compression="gzip")
    sig = all_rows[all_rows.q_BH_within_target.lt(.05)]
    for group in ("function_class","R2_T_stratum"):
        denominator = all_rows[["target",group]].drop_duplicates().groupby(group,dropna=False).target.nunique()
        recurrent = sig.groupby([group,"go_term"],dropna=False).agg(significant_targets=("target","nunique"),mean_z=("z","mean")).reset_index()
        recurrent["total_targets_in_group"] = recurrent[group].map(denominator)
        recurrent["fraction_targets"] = recurrent.significant_targets/recurrent.total_targets_in_group
        recurrent.sort_values([group,"significant_targets","go_term"],ascending=[True,False,True]).to_csv(OUT / f"tables/gs2_go_recurrent_by_{group}.csv",index=False)
    write(OUT / "tables/gs2_go_summary.json",dict(status="COMPLETE",named_targets=len(named_targets),go_sets=len(terms),
        rows=len(all_rows),targets_with_any_q_below_005=int(sig.target.nunique()),replicates_per_target=1000,
        input_hashes=hashes,completed_at=now(),
        exploratory_limit="BH within target does not control errors at the target level",R2_T_source=None if r2_path is None else str(r2_path)))


def synthetic():
    rng = np.random.Generator(np.random.PCG64(98127))
    x, y = rng.normal(size=(17,11)), rng.normal(size=(17,5))
    actual = abs_pearson(x,y)
    reference = np.abs(np.corrcoef(x.T,y.T)[:11,11:])
    assert np.allclose(actual,reference,rtol=1e-13,atol=1e-14)
    a = rng.normal(size=(6,6))
    tested, vals, _ = pairing_test(a)
    assert tested["pairings"] == 720 and tested["upper_tail_count"] >= 1
    reference_d = np.diag(a).mean()-a[~np.eye(6,dtype=bool)].mean()
    assert np.isclose(tested["D_bal"],reference_d)
    added = a + rng.normal(size=(6,1)) + rng.normal(size=(1,6))
    assert np.isclose(pairing_test(added)[0]["D_bal"],tested["D_bal"])
    assert np.allclose(pairing_test(added)[1],vals,rtol=1e-13,atol=1e-13)
    score = rng.normal(size=31)
    member = rng.integers(0,2,size=(31,7)).astype(float)
    member /= member.sum(axis=0)
    shifted = fft_shift_means(score,member)
    expected = np.stack([member.T@np.roll(score,j) for j in range(31)],axis=1)
    assert np.allclose(shifted,expected,rtol=1e-12,atol=1e-12)
    assert np.allclose(bh([.01,.04,.03,.2]),[.04,.05333333333333334,.05333333333333334,.2])
    # Duplicate removal/averaging is embodied by sparse rows with equal weights.
    aggregate = sparse.csr_matrix(([.5,.5,1.0],([0,0,1],[0,1,1])),shape=(2,2))
    assert np.array_equal(aggregate@np.array([[2.,4.],[6.,8.]]),[[4.,6.],[6.,8.]])
    audit=dict(status="PASS",synthetic_only=True,actual_data_read=False,completed_at=now(),
        checks=["Pearson matches numpy.corrcoef", "720 exact pairings including identity", "D_bal matches explicit off-diagonal mean",
                "additive class/set cancellation", "FFT agrees with all explicit circular shifts", "BH reference values", "equal probe-weight averaging"],
        python=sys.executable,blas_threads=1,workers=1)
    write(OUT / "audit/gs2_synthetic.json",audit)
    print(json.dumps(audit),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["synthetic","smoke","primary","descriptive"])
    parser.add_argument("--permutations",type=Path,default=OUT / "setup/smoke_row_permutations.npy")
    parser.add_argument("--r2-table",type=Path)
    args=parser.parse_args()
    if args.command=="synthetic": synthetic()
    elif args.command=="smoke": smoke(args.permutations)
    elif args.command=="primary": primary()
    else: descriptive(args.r2_table)


if __name__=="__main__":
    main()
