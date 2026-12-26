"""Fixed design expansion. This module never reads prediction labels."""
import argparse
import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path


def load_design(paths):
    with (Path(paths['PROTO18']) / 'protocol_tuning_ext_submodels.json').open(encoding='utf-8-sig') as f:
        protocol = json.load(f)
    validate_design(protocol)
    return protocol


def cell_design(protocol, cell_id):
    cells = [x for x in protocol['arms']['per_cell_component_lists'] if x['cell'] == cell_id]
    if len(cells) != 1:
        raise ValueError('Cell must occur exactly once in fixed registry: ' + cell_id)
    return deepcopy(cells[0])


def cell_info(protocol, cell_id):
    return next(dict(c) for c in protocol['cells'] if c['id'] == cell_id)


def candidate_modules(protocol, cell):
    if isinstance(cell, str):
        cell = cell_info(protocol, cell)
    return [m for m in protocol['applicability'][cell['cls'] + '|' + cell['target']]
            if m not in ('M_T', 'M_Gext', 'M_L3', 'M_LOCI')]


def module_families(protocol, module, cell):
    info = protocol['modules'][module]
    if module == 'M_LOCI':
        members = info['members_by_target'].get(cell['target'], info['members_by_target']['other kernel targets'])
        return list(dict.fromkeys(f for m in members for f in module_families(protocol, m, cell)))
    families = info.get('families', [])
    return list(families.get(cell['tissue'], []) if isinstance(families, dict) else families)


def components_for_modules(protocol, cell, selected_modules):
    """A_cv pool: R0 plus selected candidates, with the L2 switch applied last."""
    if isinstance(cell, str):
        cell = cell_info(protocol, cell)
    selected = set(selected_modules)
    if not selected <= set(candidate_modules(protocol, cell)):
        raise ValueError('Non-candidate module in A_cv selection')
    base = cell_design(protocol, cell['id'])['stacked_arms']['R0']
    families = [c.split('@')[0] for c in base]
    for module in candidate_modules(protocol, cell):
        if module in selected:
            families.extend(module_families(protocol, module, cell))
    label = 'L2' if 'M_L2' in selected else 'L1'
    return [f + '@' + (label if f.startswith('G') or f in ('PC', 'SEG') else 'L1')
            for f in dict.fromkeys(families)]


def secondary_tests(protocol):
    """Use explicit locked S1/S8 rows; expand the other locked definitions."""
    out = deepcopy(protocol['tests']['secondary_BH']['S1']['list'])
    counts = Counter()
    def add(code, cell, a, b, family=None):
        counts[code] += 1
        row = {k: cell[k] for k in ('cls', 'tissue', 'target', 'scheme')}
        row.update(id=code + '-%03d' % counts[code], test_type=code, arm_A=a, arm_B=b,
                   module=None, family=family or code + '|' + cell['cls'])
        out.append(row)
    for cell in protocol['cells']:
        add('S2', cell, 'A_pre', 'OLD')
        add('S3a', cell, 'R_S12r', 'R_S12')
        add('S3b', cell, 'A_pre', 'R_S12r')
        if cell['tissue'] == 'leaf':
            add('S4', cell, 'A_pre', 'A_pre^G1ext')
        add('S5', cell, 'A_pre', 'A_pre-minus-M_famnonlin')
        add('S6a', cell, 'A_cv_bwd', 'R0')
        add('S6b', cell, 'A_cv', 'A_pre')
        stored = cell_design(protocol, cell['id'])['stored_step12_arms']
        if 'R_S12_L1' in stored:
            add('S7a', cell, 'A_pre', 'R_S12_L1', 'S7a')
        if 'R_S12_L2_AMP' in stored:
            add('S7b', cell, 'A_pre', 'R_S12_L2_AMP', 'S7b')
    out.extend(deepcopy(protocol['tests']['secondary_BH']['S8']['list']))
    return out


def sensitivity_tests(protocol):
    primary = protocol['tests']['primary_list']
    s1 = protocol['tests']['secondary_BH']['S1']['list']
    result = []
    for variant, candidates in [('convex', primary + s1), ('S_evalL2', primary + s1), ('S_evalL3', primary)]:
        for item in candidates:
            if variant == 'S_evalL2' and not (item['target'] in protocol['modules']['M_L2']['targets'] and item['test_type'] in ('P1', 'P2', 'P3', 'P4', 'S1')):
                continue
            if variant == 'S_evalL3' and item['test_type'] != 'P5':
                continue
            row = deepcopy(item)
            row.update(variant=variant, source_id=item['id'], id=variant + '|' + item['id'],
                       family=variant + '|' + item['family'])
            result.append(row)
    return result


def validate_design(protocol):
    tests = protocol['tests']['primary_list']
    families = protocol['tests']['holm_families']
    if len(protocol['cells']) != 28 or len(tests) != 242 or len(families) != 44:
        raise ValueError('Fixed design cardinality changed')
    if len({x['id'] for x in tests}) != len(tests):
        raise ValueError('Duplicate test identifiers')
    observed = Counter(x['family'] for x in tests)
    if observed != Counter({f['family']: f['size'] for f in families}):
        raise ValueError('Holm family sizes differ from fixed definition')
    for f in families:
        if set(f['test_ids']) != {t['id'] for t in tests if t['family'] == f['family']}:
            raise ValueError('Holm family membership differs from fixed definition')
    for cell in protocol['cells']:
        design = cell_design(protocol, cell['id'])
        if any('@L3' in c for c in design['stacked_arms']['A_pre']):
            raise ValueError('L3 must remain outside A_pre')
        if set(components_for_modules(protocol, cell, candidate_modules(protocol, cell))) != set(design['stacked_arms']['A_pre']):
            raise ValueError('A_cv complete pool differs from A_pre')
    return True


def write_csv(path, rows, fields=None):
    from tuning_ext_common import safe_path
    path = safe_path(path)
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_design(protocol, output):
    """Only structural design data; safe to execute during task A."""
    output = Path(output)
    arms, memberships = [], []
    for cell in protocol['cells']:
        design = cell_design(protocol, cell['id'])
        for kind in ('stacked_arms', 'stored_step12_arms', 'dynamic_arms'):
            for arm, value in design[kind].items():
                arms.append(dict(cell=cell['id'], arm=arm, kind=kind,
                                 components=json.dumps(value, ensure_ascii=False)))
        all_components = sorted(set(c for pool in design['stacked_arms'].values() for c in pool))
        for component in all_components:
            family, label = component.split('@')
            modules = [m for m in protocol['applicability'][cell['cls'] + '|' + cell['target']]
                       if family in module_families(protocol, m, cell)]
            if label == 'L2': modules.append('M_L2')
            if label == 'L3': modules.append('M_L3')
            if family.startswith('G') and cell['tissue'] == 'leaf' and family != 'G1_390': modules.append('M_Gext')
            for module in modules or ['reference']:
                memberships.append(dict(cell=cell['id'], cls=cell['cls'], tissue=cell['tissue'],
                                        target=cell['target'], component=component, module=module, label=label))
    write_csv(output / 'cells.csv', protocol['cells'])
    write_csv(output / 'arms.csv', arms)
    write_csv(output / 'modules.csv', memberships)
    write_csv(output / 'tests_primary.csv', protocol['tests']['primary_list'])
    write_csv(output / 'holm_families.csv', [dict(f, test_ids=json.dumps(f['test_ids']))
                                            for f in protocol['tests']['holm_families']])
    write_csv(output / 'tests_secondary.csv', secondary_tests(protocol))
    write_csv(output / 'tests_sensitivity.csv', sensitivity_tests(protocol))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', required=True)
    args = parser.parse_args()
    import os
    os.environ['R18_PATHS'] = args.paths
    paths = json.loads(Path(args.paths).read_text(encoding='utf-8-sig'))
    export_design(load_design(paths), Path(paths['OUT18']) / 'design')


if __name__ == '__main__':
    main()
