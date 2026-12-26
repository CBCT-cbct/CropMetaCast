"""Leaf G1_390: the complete fixed G1 search with extension switched off.

run(data, args, reference, runtime, paths) is invoked by task B inside mgt.
reference is a blind-fetched same-cell G1 checkpoint; runtime is verified
tuning_run_unit from runtime_v3. No model is fitted when the script is imported.
"""
from tuning_ext_component_base import frozen_search, search_checkpoint


def run(data, args, reference, runtime, paths, *, reproduction=False):
    if args.tissue != 'leaf' or args.family != 'G1' or args.labels != 'L1':
        raise ValueError('G1_390 requires leaf G1 with L1 training labels')
    result = frozen_search(data, args, runtime, extended=bool(reproduction), paths=paths)
    return search_checkpoint(reference, result, dict(component='G1_390', training_label='L1',
        genotype_extended=bool(reproduction), environment='E-R12',
        reproduction_only=bool(reproduction), fitting_criteria_saved=False,
        coretrain_y_outer_definition='same-cell step12 L1 reference labels'))
