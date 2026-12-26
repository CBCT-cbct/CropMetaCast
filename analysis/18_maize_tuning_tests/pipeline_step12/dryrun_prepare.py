"""Prepare/score only permuted checkpoint copies. No original metric is retained."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np
import tuning_recompute as audit

SEED = 2026110520
TARGETS = ('D-glucose', 'Fructose')
DESTINATION = audit.EXTERNAL/'permuted_units'


def permute_within_groups(values, ids, groups, token):
    """A reproducible row derangement in each group, shared by paired arms.

    This routine has no access to predictions and computes no label metric.
    Sorting IDs before assigning permutations makes it robust to row order.
    """
    values, ids, groups = np.asarray(values), np.asarray(ids, str), np.asarray(groups)
    audit.require(values.ndim == 1 and ids.shape == groups.shape == values.shape, 'Invalid permutation vectors')
    audit.require(np.isfinite(values).all(), 'Dry-run donor labels must be finite')
    result = values.copy()
    records = []
    for group in sorted(set(groups.tolist())):
        positions = np.flatnonzero(groups == group)
        positions = positions[np.argsort(ids[positions])]
        audit.require(len(positions) > 1, 'Cannot permute a singleton group')
        seed_bytes = hashlib.sha256(f'{SEED}|{token}|{group}'.encode()).digest()
        generator = np.random.default_rng(int.from_bytes(seed_bytes[:8], 'little'))
        cycle = generator.permutation(len(positions))
        source = np.empty(len(positions), int)
        source[cycle] = np.roll(cycle, 1)
        audit.require(np.all(source != np.arange(len(positions))), 'Permutation has fixed positions')
        result[positions] = values[positions[source]]
        audit.require(not np.array_equal(result[positions], values[positions]), 'Permutation did not change labels')
        records.append(dict(group=int(group), n=len(positions), fixed_positions=0,
                            mapping_sha256=hashlib.sha256(source.astype('<i8').tobytes()).hexdigest()))
    return result, records


def selected_jobs(inventory):
    return [inventory.find(('leaf', target, 'random', 'L1', family), fold)
            for target in TARGETS for fold in range(7) for family in ('T1', 'G1')]


def prepare(inputs, destination=DESTINATION):
    _, inventory, _, _ = audit.load_inputs(inputs)
    source = audit.Files(audit.REMOTE, 'compute-host')
    jobs = selected_jobs(inventory)
    reader = audit.UnitReader(source, source_hashes=audit.read_json(Path(inputs)/'runtime_source_hashes.json'))
    reader.preflight(jobs)
    records = []
    for i in range(0, len(jobs), 2):
        pair = jobs[i:i+2]
        loaded = reader.load(pair)
        for job in pair:
            root = audit.unit_path(job)
            cp = loaded[root]
            # No prediction arithmetic, losses, fitting, R2, or summary statistics have run.
            token = '|'.join(str(job[k]) for k in ('tissue', 'target', 'scheme', 'outer_fold'))
            outer, outer_record = permute_within_groups(cp['y_eval'], cp['eval_ids'],
                np.full(len(cp['eval_ids']), job['outer_fold']), token+'|outer')
            inner, inner_record = permute_within_groups(cp['oof_y_eval'], cp['core_train_ids'],
                cp['inner_fold_index'], token+'|inner')
            cp['y_eval'], cp['oof_y_eval'] = outer, inner
            # Identity explicitly distinguishes these derived artifacts from real units.
            derived_fingerprint = audit.digest((str(cp['fingerprint'].item())+'|permuted|'+str(SEED)).encode())
            cp['fingerprint'] = np.asarray(derived_fingerprint)
            folder = audit.safe_output(destination/root)
            folder.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **cp)
            raw = buffer.getvalue()
            (folder/'checkpoint.npz').write_bytes(raw)
            completion = dict(reader.metadata[root])
            upstream_sha = completion['checkpoint_sha256']
            completion.update(checkpoint_sha256=audit.digest(raw), checkpoint_relative='checkpoint.npz',
                fingerprint=derived_fingerprint,
                permutation=dict(all_metric_labels_permuted=True, seed=SEED, outer=outer_record,
                                 inner=inner_record, source_checkpoint_sha256=upstream_sha))
            audit.write_json(folder/'completion.json', completion)
            records.append(dict(unit_id=job['unit_id'], unit=root, source_checkpoint_sha256=upstream_sha,
                permuted_checkpoint_sha256=completion['checkpoint_sha256'], outer=outer_record, inner=inner_record))
        print(f'Prepared permuted checkpoint pair {i//2+1}/14; original labels/metrics not saved.', flush=True)
    audit.write_json(audit.REPORT/'dryrun_permutation_manifest.json', dict(seed=SEED, checkpoints=records,
        original_checkpoints_persisted=False, original_completion_metrics_retained=False,
        source_transfer_bytes=source.transferred))


def run_permuted(inputs, out, inventory, weights, partitions):
    started = time.perf_counter()
    jobs = selected_jobs(inventory)
    reader = audit.UnitReader(audit.Files(DESTINATION), permuted=True).preflight(jobs)
    pooled, tests, stacking_records = {}, [], []
    for target in TARGETS:
        saved = {'T1': [], 'G1': [], 'DryStack_T1_G1': []}
        for fold in range(7):
            pair = [inventory.find(('leaf', target, 'random', 'L1', family), fold) for family in ('T1', 'G1')]
            loaded = reader.load(pair)
            reference = loaded[audit.unit_path(pair[0])]
            components, truth, assignment = audit.project_components(loaded, pair, reference, target)
            audit.validate_geometry(reference, partitions['leaf', 'random'], fold, assignment)
            reconstructed = audit.stack12(components, truth, assignment)
            predictions = {name: value['pred'] for name, value in components.items()}
            predictions['DryStack_T1_G1'] = reconstructed.pred
            for name, prediction in predictions.items():
                saved[name].append(audit.FoldPrediction(fold, reference['eval_rows'], reference['eval_ids'],
                                                       reference['y_eval'], prediction))
            stacking_records.append(dict(target=target, fold=fold, label_state='permuted',
                candidate_pool='G1;T1', selected=';'.join(reconstructed.selected), method=reconstructed.method,
                penalty=reconstructed.penalty, permuted_inner_loss=reconstructed.loss))
        for name, folds in saved.items():
            pooled[('leaf', target, 'random', 'L1', name)] = audit.pool_folds(folds, partitions['leaf', 'random'])
        for family, arm in (('DRY_component', 'T1'), ('DRY_stack', 'DryStack_T1_G1')):
            tests.append(dict(family=family, tissue='leaf', target=target, scheme='random',
                              arm_A=arm, arm_B='G1', train_labels='L1'))
    contrasts, metrics = audit.score_tests(tests, pooled, weights, primary=False, label_state='permuted')
    audit.write_csv(out/'dryrun_contrasts.csv', contrasts)
    audit.write_csv(out/'dryrun_metrics.csv', metrics)
    audit.write_csv(out/'dryrun_stacking.csv', stacking_records)
    return dict(status='passed', label_state='permuted', primary_tests_executed=0,
        donor_checkpoints=len(jobs), donor_targets=list(TARGETS), outer_folds=7, stack_fits=len(stacking_records),
        dry_contrasts=len(contrasts), bootstrap_B=10000, holm_families=['DRY_component', 'DRY_stack'],
        full_protocol_map_rows=700, real_label_metrics_computed=False,
        note='Four rehearsal contrasts, not substitutions for the 50 primary tests; no completed combination units are used.',
        scoring_seconds=time.perf_counter()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, default=audit.REPORT/'inputs')
    args = parser.parse_args()
    prepare(args.inputs)
