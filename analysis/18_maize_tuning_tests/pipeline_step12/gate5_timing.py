"""Project the full deterministic inventory from complete, audited pilot units."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from tuning_schedule import atomic, inventory, now, signature, validate_inventory, worker_count
from tuning_run_unit import slug, sha, verify_inputs, source_hashes
from tuning_postprocess import read_completed, _source_hashes

def pilot_path(out,job):
    family='Stack12' if job['operation']=='combine' else job['family']
    return out/'units/pilot'/job['tissue']/slug(job['target'])/job['scheme']/job['labels']/f"outer_{job['outer_fold']:02d}"/family/'completion.json'

def timing_class(job):
    if job['operation']=='baseline':
        return (job['tissue'],'baseline_FE' if job['tissue']=='kernel' and job['target']=='log2(Oleic/Linoleic)' else 'baseline')
    return (job['tissue'],job['family'])


def estimate_reference(paths):
    path = Path(paths.get('compute_estimate', Path(paths['project']) / 'reports/step12_20261028/protocol/compute_estimate_step12.csv'))
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    total = sum((Decimal(row['核时']) for row in rows), Decimal(0))
    if not total.is_finite() or total <= 0:
        raise ValueError('Fixed compute estimate must contain a positive finite core-hour total')
    return dict(path=str(path), sha256=sha(path), core_hours=float(total),
                summation='Exact decimal sum of the fixed CSV core-hours column', rows=len(rows))


def prerequisites(paths, out):
    path = Path(paths.get('gates', out / 'gates.json'))
    if not path.is_file():
        return dict(passed=False, reason='G1-G4 gate record absent', path=str(path))
    gates = json.loads(path.read_text(encoding='utf-8-sig'))
    gates = gates.get('gates', gates)
    if isinstance(gates, list):
        gates = {str(g.get('gate', g.get('name', ''))): g for g in gates}
    checks = {k: isinstance(gates.get(k), dict) and
              (gates[k].get('status') in ('pass', 'passed') or gates[k].get('passed') is True)
              for k in ('G1', 'G2', 'G3', 'G4')}
    return dict(passed=all(checks.values()), checks=checks, path=str(path), sha256=sha(path),
                G4_requires_final_pass_not_base_audit=True)

def _run_checked(paths,report_record=None):
    paths = dict(paths)
    for key in ('project', 'data', 'out', 'cache', 'design'):
        paths[key] = Path(paths[key]).resolve()
    out=paths['out'];doc=inventory();jobs=doc['jobs'];missing=[];measurements=[];invalid=[]
    validate_inventory(doc)
    paths['input_manifest'] = Path(paths.get('input_manifest', out / 'input_manifest.json'))
    current_inputs = verify_inputs(paths)
    reference = estimate_reference(paths)
    # The budget source must be part of the same verified input inventory.
    manifest = json.loads(paths['input_manifest'].read_text(encoding='utf-8-sig'))
    if not any(r.get('actual_sha256') == reference['sha256'] and
               str(r.get('path', '')).replace('\\', '/').endswith('/compute_estimate_step12.csv')
               for r in manifest['records']):
        raise ValueError('Compute estimate CSV is absent from the verified input manifest')
    required = prerequisites(paths, out)
    script_cache = {}
    for job in jobs:
        if not job['pilot']: continue
        path=pilot_path(out,job)
        if not path.is_file(): missing.append(dict(key=job['key'],reason='completion absent'));continue
        try:
            value, _, _ = read_completed(path.parent, inputs_signature=current_inputs['signature'], script_cache=script_cache)
            config = value['unit']
            for field in ('tissue', 'target', 'scheme', 'labels', 'outer_fold'):
                if config[field] != job[field]:
                    raise ValueError('Pilot context mismatch: ' + field)
            expected_family = 'Stack12' if job['operation'] == 'combine' else job['family']
            if config.get('stage') != 'pilot' or config.get('family') != expected_family:
                raise ValueError('Pilot stage/family mismatch')
            if job['operation'] == 'model':
                if config.get('unit_id') != job['unit_id'] or value['script_hashes'] != source_hashes(job['family']):
                    raise ValueError('Pilot stable unit ID or complete source set mismatch')
            elif value['script_hashes'] != _source_hashes(job['operation']):
                raise ValueError('Postprocess complete source set mismatch')
        except Exception as exc:
            detail = dict(key=job['key'], reason='Pilot integrity validation failed: ' + str(exc))
            missing.append(detail); invalid.append(detail); continue
        if value.get('status')!='complete' or value.get('counts_as_full_pilot') is not True:
            missing.append(dict(key=job['key'],reason='not a completed full-search pilot'));continue
        cpu=value.get('cpu_seconds_total')
        if isinstance(cpu,bool) or not isinstance(cpu,(int,float)) or not math.isfinite(cpu) or cpu<=0:
            missing.append(dict(key=job['key'],reason='measured process and child CPU seconds absent'));continue
        wall=value.get('seconds_total')
        if isinstance(wall,bool) or not isinstance(wall,(int,float)) or not math.isfinite(wall) or wall<=0:
            missing.append(dict(key=job['key'],reason='Finite measured wall seconds absent'));continue
        measurements.append(dict(key=job['key'],unit_id=job['unit_id'],timing_class=timing_class(job),labels=job['labels'],
            cpu_seconds=cpu,wall_seconds=value['seconds_total'],completion=str(path),sha256=sha(path)))
    result=dict(gate='G5',status='fail' if invalid else 'pending',passed=False,generated_at_utc=now(),
                expected_pilots=doc['pilot_count'],complete_pilots=len(measurements),missing=missing,measurements=measurements,
                invalid_pilots=invalid, prerequisite_audit=required, inputs_signature=current_inputs['signature'],
                inventory_signature=signature(doc),
                estimate_method='Measured single-thread parent+child CPU seconds; average by tissue/family and label where available; absent-label timing borrows that family across observed labels, explicitly counted. One unit is not an uncertainty interval.',
                original_estimate_core_hours=reference['core_hours'], original_estimate_reference=reference,
                report_threshold_multiplier=1.5,
                limitations=['Only one tissue/family pilot is required; target/scheme-dependent runtime and L2 preprocessing overhead can vary.',
                             'Kernel combination timing is measured on an L1 non-AMP pilot; extra L2 AMP stacking overhead is not separately sampled.'])
    if not missing:
        bins=defaultdict(list);specific=defaultdict(list)
        for row in measurements:
            bins[tuple(row['timing_class'])].append(row['cpu_seconds'])
            specific[tuple(row['timing_class'])+(row['labels'],)].append(row['cpu_seconds'])
        projections=defaultdict(lambda:dict(n_units=0,projected_core_seconds=0.,borrowed_other_label_units=0,borrowed_from_labels=[]))
        total=0.
        for job in jobs:
            cls=timing_class(job);explicit=specific.get(cls+(job['labels'],))
            vals=explicit or bins.get(cls)
            if not vals: raise ValueError('No pilot for timing class '+str(cls))
            seconds=statistics.mean(vals);total+=seconds
            row=projections['/'.join(cls)+(('/'+job['labels']) if job['operation']!='baseline' else '')]
            row['n_units']+=1;row['projected_core_seconds']+=seconds
            row['borrowed_other_label_units']+=int(explicit is None)
            if explicit is None:
                row['borrowed_from_labels']=sorted({m['labels'] for m in measurements if tuple(m['timing_class'])==cls})
        hours=total/3600.;ratio=hours/result['original_estimate_core_hours']
        result.update(projection=projections,projected_core_hours=hours,estimate_multiplier=ratio,
                      projected_wall_days=hours/worker_count(paths.get('workers'))/24,
                      projection_workers=worker_count(paths.get('workers')),
                      measured_pilot_core_hours=sum(m['cpu_seconds'] for m in measurements)/3600.,
                      projected_campaign_core_hours=hours+sum(m['cpu_seconds'] for m in measurements)/3600.,
                      projection_signature=signature(dict(measurements=measurements,projected_core_hours=hours)),
                      status='pass' if ratio<=1.5 and required['passed'] else 'requires_timing_report' if ratio>1.5 else 'pending_final_G4',
                      passed=ratio<=1.5 and required['passed'])
        if ratio>1.5 and report_record:
            record=json.loads(Path(report_record).read_text(encoding='utf-8'))
            if record.get('projection_signature')!=result['projection_signature'] or not record.get('reported_to_user_at'):
                raise ValueError('Timing report record must identify this exact projection and actual user-report time')
            reported = datetime.fromisoformat(str(record['reported_to_user_at']).replace('Z', '+00:00'))
            if reported.tzinfo is None or reported > datetime.now(timezone.utc):
                raise ValueError('User report time must be a real timezone-aware past timestamp')
            result.update(status='pass' if required['passed'] else 'pending_final_G4',passed=required['passed'],exceedance_report_record=record)
    atomic(out/'gate5_result.json',result)
    return result


def run(paths, report_record=None):
    # A later failed verification must revoke this report instead of leaving a
    # stale prior PASS file in place. gates.json promotion remains explicit.
    try:
        return _run_checked(paths, report_record)
    except Exception as exc:
        result = dict(gate='G5', status='fail', passed=False, generated_at_utc=now(),
                      error=type(exc).__name__, reason=str(exc),
                      no_valid_timing_projection_certified=True)
        atomic(Path(paths['out']) / 'gate5_result.json', result)
        return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--paths',required=True,type=Path)
    parser.add_argument('--report-record',type=Path)
    args=parser.parse_args();result=run(json.loads(args.paths.read_text(encoding='utf-8-sig')),args.report_record)
    print(json.dumps({k:v for k,v in result.items() if k not in ('measurements','projection','missing')},ensure_ascii=True))
    raise SystemExit(0 if result['passed'] else 3)
