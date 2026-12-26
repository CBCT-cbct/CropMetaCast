"""PlantCaduceus P1/P2 selection using the locked fit_two_kernel.

run_many groups target/label members with identical training rows, sharing
eigendecompositions. Each job supplies key, six inner folds, outer fold and
same-cell G1 reference. Folds are exported from E-R12 step12Data.fold; primary
evaluation labels are always L1 even when training_label is L2.
"""
import numpy as np
from tuning_ext_component_base import (assemble, assert_scope, inner_criterion,
                                quiet_fitting, require_execution)

TARGETS = ('Linoleic acid', 'log2(Oleic/Linoleic)')
FIT_FIELDS = ('w', 'delta', 'h2', 'delta_edge', 'w_base_edge', 'w_final_edge',
              'n_grid', 'w0', 'w_base_best')


def group_folds(items):
    groups = {}
    for key, fold in items:
        assert_scope(fold)
        token = np.asarray(fold['train_rows'], dtype='<i8').tobytes()
        groups.setdefault(token, []).append((key, fold))
    return list(groups.values())


def fit_group(core, pair, items):
    """Call locked fitting code; do not pass outer labels as a fit input."""
    members = [(key, np.asarray(f['train_rows']), np.asarray(f['y_train']),
                np.asarray(f['eval_rows']), np.zeros(len(f['eval_rows']))) for key, f in items]
    with quiet_fitting():
        fitted = core.fit_two_kernel(*pair, members)
    answer = {}
    for key, value in fitted.items():
        answer[key] = dict(pred=np.asarray(value['pred']),
                           config={k: value[k] for k in FIT_FIELDS if k in value})
    del fitted
    return answer


def run_many(jobs, core, Kz, marker_count, real_prior_kernels, paths):
    require_execution(paths, 'E-R16')
    jobs = list(jobs)
    if len({j['key'] for j in jobs}) != len(jobs):
        raise ValueError('Component job keys must be unique')
    for job in jobs:
        if job['outer']['target'] not in TARGETS or job['outer']['tissue'] != 'kernel':
            raise ValueError('PC applies only to kernel Linoleic acid and O/L')
        if job['outer']['label'] not in ('L1', 'L2') or len(job['inner']) != 6:
            raise ValueError('PC requires L1/L2 and six inner folds')
    pairs = core.kernel_pairs(Kz, marker_count, real_prior_kernels)
    predictions = {j['key']: {v: [] for v in ('P1', 'P2')} for j in jobs}
    configurations = {j['key']: {v: [] for v in ('P1', 'P2')} for j in jobs}
    for k in range(6):
        for group in group_folds([(j['key'], j['inner'][k]) for j in jobs]):
            for variant in ('P1', 'P2'):
                fits = fit_group(core, pairs[variant], group)
                for key, _ in group:
                    predictions[key][variant].append(fits[key]['pred'])
                    configurations[key][variant].append(fits[key]['config'])
    selected = {}
    for job in jobs:
        key = job['key']
        criteria = {v: np.mean([inner_criterion(f, p) for f, p in
                      zip(job['inner'], predictions[key][v])]) for v in ('P1', 'P2')}
        selected[key] = min(('P1', 'P2'), key=lambda v: (criteria[v], v != 'P1'))
        del criteria
    outer_fits = {}
    for variant in ('P1', 'P2'):
        for group in group_folds([(j['key'], j['outer']) for j in jobs if selected[j['key']] == variant]):
            outer_fits.update(fit_group(core, pairs[variant], group))
    output = {}
    for job in jobs:
        key, variant = job['key'], selected[job['key']]
        output[key] = assemble(job['reference'], job['outer'], job['inner'],
            predictions[key][variant], outer_fits[key]['pred'], {'variant': variant},
            dict(component='PC', environment='E-R16', training_label=job['outer']['label'],
                 variant=variant, inner_configurations=configurations[key][variant],
                 outer_configuration=outer_fits[key]['config'], fitting_criteria_saved=False,
                 one_se_definition='same predictions; protocol specifies only the P1/P2 selector',
                 coretrain_y_outer_definition='same-cell step12 L1 reference labels'))
    return output


def run(job, core, Kz, marker_count, real_prior_kernels, paths):
    return run_many([job], core, Kz, marker_count, real_prior_kernels, paths)[job['key']]
