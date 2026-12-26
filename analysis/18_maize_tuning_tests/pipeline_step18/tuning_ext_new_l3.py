"""G1@L3 Lysine and T1@L3 / extended G1@L3 D-malic acid, P5 only."""
from tuning_ext_component_base import frozen_search, search_checkpoint
from tuning_ext_labels_l2l3 import training_adapter


def run(data, args, reference, runtime, label_model, raw, covariates, paths, *, reproduction=False):
    valid = {('kernel', 'Lysine', 'G1'), ('leaf', 'D-malic acid', 'T1'),
             ('leaf', 'D-malic acid', 'G1')}
    if (args.tissue, args.target, args.family) not in valid:
        raise ValueError('L3 component is outside the three locked P5 families')
    extended = args.tissue == 'leaf' and args.family == 'G1'
    transform = None if reproduction else training_adapter(label_model, raw, covariates, paths)
    result = frozen_search(data, args, runtime, extended=extended,
                           label_transform=transform, paths=paths)
    excluded = [dict(inner_fold=f['inner_fold'], rows=f.get('tuning_ext_missing_day_exclusions', []).tolist()
                     if hasattr(f.get('tuning_ext_missing_day_exclusions'), 'tolist') else [])
                for f in result['inner'] + [result['outer']]]
    return search_checkpoint(reference, result, dict(component=args.family + '@L3',
        training_label='L1' if reproduction else 'L3', genotype_extended=extended,
        environment='E-R12', reference_only='P5', reproduction_only=bool(reproduction),
        missing_run_day_exclusions=excluded, fitting_criteria_saved=False,
        coretrain_y_outer_definition='same-cell step12 L1 reference labels'))
