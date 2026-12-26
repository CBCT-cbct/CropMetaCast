"""G5a/G5 orchestration. Never calculate any statistic before permuting labels.

Erratum E4 defines six injected cells and their expected contrast directions.
It changes the dry-run gate only; primary contrasts and Holm families remain
the locked protocol's. Task A only tests this module on synthetic fixtures.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from tuning_ext_arms import assemble_outer, combine_outer_tables, normalize_bundle
from tuning_ext_stats import EvaluationAuthorization, evaluate_tests, pooled_r2, prediction_provider


SEED = 20261105
POSITIVE_CONTROL_REFERENCE = 'errata/E4_positive_control.md'


def default_injection_plan():
    """Task 20261105-24 E4: four SEG cells and two G1_390 cells."""
    items = []
    for cls, target, component in (
        ('KA', 'Methionine', 'SEG@L1'),
        ('KF', 'log2(Oleic/Linoleic)', 'SEG@L2'),
        ('LS', 'D-glucose', 'G1_390@L1'),
    ):
        seg = component.startswith('SEG@')
        for scheme in ('random', 'genetic'):
            items.append(dict(cell='|'.join((cls, target, scheme)), component=component,
                              module='M_SEG' if seg else 'M_Gext',
                              arm_A='A_pre' if seg else 'A_pre^G1ext',
                              arm_B='A_pre-minus-M_SEG' if seg else 'A_pre^G1_390',
                              expected_direction='improvement_tuning' if seg else 'negative_ci_upper'))
    return dict(clarification_reference=POSITIVE_CONTROL_REFERENCE, cells=items)


def permute_within(values, groups, rng):
    result = np.asarray(values,dtype=float).copy()
    groups = np.asarray(groups)
    if result.ndim != 1 or groups.shape != result.shape:
        raise ValueError('Permutation groups must share the label axis')
    for group in np.unique(groups):
        positions = np.flatnonzero((groups == group) & np.isfinite(result))
        result[positions] = result[rng.permutation(positions)]
    return result


def injected_labels(permuted, prediction, *, amount=.5):
    y, p = np.asarray(permuted,dtype=float), np.asarray(prediction,dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    if y.shape != p.shape or valid.sum() < 2 or np.std(p[valid]) == 0:
        raise ValueError('Positive-control prediction must have positive variance')
    result = y.copy()
    result[valid] += amount*np.std(y[valid])*(p[valid]-np.mean(p[valid]))/np.std(p[valid])
    return result


def permuted_bundle(bundle, cell_id, outer_fold, *, injection_component=None):
    source = normalize_bundle(bundle)
    # Stable keyed streams avoid iteration-order changes and keep null/control permutations equal.
    digest = hashlib.sha256((cell_id+'|'+str(outer_fold)).encode('utf-8')).digest()
    rng = np.random.default_rng(np.random.SeedSequence([SEED,int.from_bytes(digest[:4],'little')]))
    result = deepcopy(source)
    result['oof_y_eval'] = permute_within(source['oof_y_eval'],source['inner_fold_index'],rng)
    result['y_eval'] = permute_within(source['y_eval'],np.zeros(len(source['y_eval']),dtype=int),rng)
    for label in ('y_eval_L2','y_eval_L3'):
        if label in source:
            result[label] = permute_within(source[label],np.zeros(len(source[label]),dtype=int),rng)
    if injection_component is not None:
        component = result['components'][injection_component]
        # Standardize within each held-out subset, just as the permutation strata.
        inner = result['inner_fold_index']
        for fold in np.unique(inner):
            idx = inner == fold
            result['oof_y_eval'][idx] = injected_labels(result['oof_y_eval'][idx],np.asarray(component['oof_pred'])[idx])
        result['y_eval'] = injected_labels(result['y_eval'],component['y_pred'])
    result['permutation_receipt'] = dict(seed=SEED,permuted_within_evaluation_folds=True,
                                         cell=cell_id,outer_fold=int(outer_fold),injection_component=injection_component)
    return result


def synthetic_checkpoint(template, *, seed):
    """Full-size synthetic model checkpoint preserving all partition and ID arrays."""
    rng = np.random.default_rng(seed)
    result = {k:np.asarray(v).copy() for k,v in template.items()}
    for name in ('y_pred','oof_pred','y_eval','oof_y_eval','coretrain_y_outer'):
        if name in result:
            old = np.asarray(result[name],dtype=float)
            result[name] = np.where(np.isfinite(old),rng.normal(size=old.shape),np.nan)
    result['tuning_ext_meta_json'] = np.array(json.dumps(dict(synthetic_only=True,seed=int(seed))))
    return result


def synthetic_bundle(template, protocol, cell_id, *, seed):
    """Fill every registered component using the actual template row/fold axes."""
    from tuning_ext_registry import cell_design, candidate_modules, components_for_modules
    rng = np.random.default_rng(seed)
    result = deepcopy(normalize_bundle(template))
    n, m = len(result['oof_y_eval']),len(result['y_eval'])
    design = cell_design(protocol,cell_id)
    components = set(c for pool in design['stacked_arms'].values() for c in pool)
    # Include every combination of switched/unswitched A_cv component labels.
    candidates = candidate_modules(protocol,cell_id)
    components.update(components_for_modules(protocol,cell_id,candidates))
    components.update(components_for_modules(protocol,cell_id,[x for x in candidates if x != 'M_L2']))
    result['components'] = {name:dict(oof_pred=rng.normal(size=n),y_pred=rng.normal(size=m)) for name in sorted(components)}
    stored = {name:rng.normal(size=m) for name in design['stored_step12_arms']}
    return result,stored


def validate_injection_plan(plan, protocol):
    """Accept exactly E4's six cells, components and original contrast directions."""
    if str(plan.get('clarification_reference', '')).replace('\\', '/') != POSITIVE_CONTROL_REFERENCE:
        raise ValueError('Positive-control plan must reference ' + POSITIVE_CONTROL_REFERENCE)
    items = plan['cells']
    expected = {x['cell']: x for x in default_injection_plan()['cells']}
    if len(items) != 6 or {x['cell'] for x in items} != set(expected):
        raise ValueError('E4 positive control requires exactly the six registered cells')
    from tuning_ext_registry import cell_info,cell_design
    for item in items:
        cell = cell_info(protocol,item['cell'])
        if any(item.get(k) != value for k, value in expected[item['cell']].items()):
            raise ValueError('Positive-control cell, component or contrast differs from E4')
        if cell['tissue'] != ('leaf' if item['module'] == 'M_Gext' else 'kernel'):
            raise ValueError('Positive-control tissue differs from E4')
        design = cell_design(protocol,item['cell'])
        known = set(design['stacked_arms']) | set(design['stored_step12_arms']) | set(design['dynamic_arms'])
        if item['arm_A'] not in known or item['arm_B'] not in known:
            raise ValueError('E4 comparison is absent from the locked arm registry')
        if not any(item['component'] in pool for pool in design['stacked_arms'].values()):
            raise ValueError('E4 injection component is absent from the locked arm registry')
        matches = [t for t in protocol['tests']['primary_list']
                   if t['test_type'] == 'P4' and t['cls'] == cell['cls']
                   and t['target'] == cell['target'] and t['scheme'] == cell['scheme']
                   and all(t[k] == item[k] for k in ('module', 'arm_A', 'arm_B'))]
        if len(matches) != 1:
            raise ValueError('E4 contrast must match exactly one locked primary test')


def positive_control_rows(primary, plan):
    """Reuse primary-test verdicts so the registered Holm families stay intact."""
    result = []
    for item in plan['cells']:
        matches = [r for r in primary if r['test_type'] == 'P4'
                   and '|'.join((r.get('class', r.get('cls')), r['target'], r['scheme'])) == item['cell']
                   and all(r[k] == item[k] for k in ('module', 'arm_A', 'arm_B'))]
        if len(matches) != 1:
            raise ValueError('Missing or duplicated E4 primary contrast')
        result.append(dict(matches[0], cell=item['cell'], component=item['component'],
                           expected_direction=item['expected_direction'],
                           clarification_reference=plan['clarification_reference']))
    return result


def run_pipeline(rt, protocol, provider, weights, weight_ids, *, injection_plan=None):
    """provider(cell, outer) -> aligned bundle, stored comparators; returns permuted data only."""
    auth = EvaluationAuthorization('permuted',dict(seed=SEED,permuted_within_evaluation_folds=True))
    if injection_plan is not None:
        validate_injection_plan(injection_plan,protocol)
    injection = {x['cell']:x for x in injection_plan['cells']} if injection_plan else {}
    predictions, selection_rows, weights_rows, guards = {}, [], [], []
    for cell in protocol['cells']:
        combined = {'nnls':[],'convex':[]}
        for outer in range(7):
            bundle, stored = provider(cell,outer)
            permuted = permuted_bundle(bundle,cell['id'],outer,
                                        injection_component=injection.get(cell['id'],{}).get('component'))
            for method in combined:
                result = assemble_outer(rt,protocol,cell['id'],outer,permuted,stored,method=method)
                combined[method].append(result)
                selection_rows.extend(result['selections'])
                guards.extend(result['guard_events'])
        for method,results in combined.items():
            suffix = ('convex',) if method=='convex' else ()
            for arm in results[0]['predictions']:
                predictions[(cell['id'],arm)+suffix] = combine_outer_tables([r['predictions'][arm] for r in results])
            for outer,result in enumerate(results):
                for arm,fit in result['fits'].items():
                    for component,weight in zip(fit['component_names'],fit['weights']):
                        weights_rows.append(dict(cell=cell['id'],outer_fold=outer,arm=arm,method=method,
                                                 component=component,weight=float(weight)))
    score_provider = prediction_provider(predictions,weights,weight_ids)
    primary = evaluate_tests(protocol['tests']['primary_list'],score_provider,authorization=auth,
                             expected_families=protocol['tests']['holm_families'])
    from tuning_ext_registry import secondary_tests,sensitivity_tests
    secondary = evaluate_tests(secondary_tests(protocol),score_provider,authorization=auth,method='bh')
    sensitivity = []
    for variant in ('convex','S_evalL2','S_evalL3'):
        tests = [t for t in sensitivity_tests(protocol) if t['variant']==variant]
        for secondary_flag in (False,True):
            group = [t for t in tests if t['test_type'].startswith('S')==secondary_flag]
            sensitivity.extend(evaluate_tests(group,score_provider,authorization=auth,method='bh' if secondary_flag else 'holm'))
    controls = positive_control_rows(primary,injection_plan) if injection_plan else []
    apre = [float(pooled_r2(table['y_eval'],table['y_pred'],authorization=auth)[0])
            for key,table in predictions.items() if len(key)==2 and key[1]=='A_pre']
    return dict(predictions=predictions,primary=primary,secondary=secondary,sensitivity=sensitivity,
                controls=controls,A_pre_R2=apre,acv_selection=selection_rows,stack_weights=weights_rows,
                guard_events=guards,authorization=auth)


def assess_gate(null, positive):
    count = len(null['primary'])
    improved = sum(r['verdict_tuning']=='improved' for r in null['primary'])
    median = float(np.median(null['A_pre_R2']))
    controls = positive['controls']
    expected = {x['cell']: x for x in default_injection_plan()['cells']}
    plan_valid = (len(controls) == 6 and {r.get('cell') for r in controls} == set(expected)
                  and all(all(r.get(k) == value for k, value in expected[r['cell']].items())
                          for r in controls))
    seg = [r for r in controls if r.get('module') == 'M_SEG']
    g1 = [r for r in controls if r.get('module') == 'M_Gext']
    positive_count = sum(r['verdict_tuning']=='improved' for r in seg)
    negative_count = sum(r['dR2'] < 0 and r['dR2_hi'] < 0 for r in g1)
    cells = len({key[0] for key in null['predictions']})
    passed = (cells==28 and count==242 and improved<=5 and median<=.01
              and plan_valid and len(seg)==4 and positive_count>=3
              and len(g1)==2 and negative_count==2)
    return dict(status='PASS' if passed else 'FAIL',cells=cells,primary_count=count,
                null_improved=improved,null_median_A_pre_R2=median,positive_improved=positive_count,
                positive_cells=len(controls),positive_plan_valid=plan_valid,
                SEG_cells=len(seg),SEG_improved=positive_count,G1_390_cells=len(g1),
                G1_390_negative_ci_upper=negative_count,
                clarification_reference=POSITIVE_CONTROL_REFERENCE,
                seed=SEED,labels='permuted_only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',required=True)
    parser.add_argument('--job',required=True,help='Explicit full-size aligned bundle manifest; all paths registered centrally')
    parser.add_argument('--stage',choices=['pre','full'],required=True)
    args = parser.parse_args()
    import os
    os.environ['R18_PATHS'] = args.paths
    from tuning_ext_common import load_paths,read_json,require_stage,runtime,atomic_json
    from tuning_ext_registry import load_design,write_csv
    paths = load_paths(args.paths)
    require_stage('B',paths)
    job,protocol = read_json(args.job),load_design(paths)
    if args.stage=='full':
        for gate in ('G0_inputs','G1_c2_full'):
            if read_json(Path(paths['OUT18'])/'gates'/(gate+'.json')).get('status')!='PASS':
                raise PermissionError('Full dryrun requires '+gate)
    plan = job.get('injection_plan',default_injection_plan())
    validate_injection_plan(plan,protocol)
    def provider(cell,outer):
        item = job['cells'][cell['id']][outer]
        with np.load(paths[item['path_key']],allow_pickle=False) as data:
            bundle = {k:data[k].copy() for k in ('oof_y_eval','inner_fold_index','line','y_eval')}
            for optional in ('y_eval_L2','y_eval_L3'):
                if optional in data: bundle[optional] = data[optional].copy()
            bundle['components'] = {str(name):dict(oof_pred=data['oof_pred'][:,i].copy(),y_pred=data['y_pred'][:,i].copy())
                                    for i,name in enumerate(data['component_names'])}
            stored = {str(name):data['stored_y_pred'][:,i].copy() for i,name in enumerate(data['stored_arm_names'])}
        return bundle,stored
    weights = {t:np.load(paths[item['weights_path_key']],mmap_mode='r',allow_pickle=False) for t,item in job['bootstrap'].items()}
    ids = {t:read_json(paths[item['ids_path_key']]) for t,item in job['bootstrap'].items()}
    rt = runtime()
    null = run_pipeline(rt,protocol,provider,weights,ids)
    positive = run_pipeline(rt,protocol,provider,weights,ids,injection_plan=plan)
    root = Path(paths['OUT18'])/('dryrun_pre' if args.stage=='pre' else 'dryrun')
    for name,result in [('null',null),('positive',positive)]:
        folder = root/name
        write_csv(folder/'stats/contrasts_primary.csv',result['primary'])
        write_csv(folder/'stats/contrasts_secondary.csv',result['secondary'])
        write_csv(folder/'stats/contrasts_sensitivity.csv',result['sensitivity'])
        write_csv(folder/'stats/positive_controls.csv',result['controls'])
        from tuning_ext_stats import module_contributions
        contributions = module_contributions(result['primary'],result['secondary'])
        write_csv(folder/'stats/module_contributions.csv',contributions)
        from tuning_ext_fig import make_figures
        make_figures(result['primary'],contributions,result['acv_selection'],folder/'figures',authorization=result['authorization'])
    atomic_json(Path(paths['OUT18'])/'gates'/('G5a_dryrun.json' if args.stage=='pre' else 'G5_dryrun.json'),assess_gate(null,positive))


if __name__ == '__main__':
    main()
