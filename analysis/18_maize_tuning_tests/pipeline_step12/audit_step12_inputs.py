"""Read-only step12 input audit and migration inventory (stdlib only).

Never imports locked modules or trains models. Existing audit outputs are never
overwritten: subsequent runs are stored below OUT12/logs/input_audit_<timestamp>.
Static import discovery is conservative, not a proof of runtime completeness.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
PROJECT = Path('maize_project')
DATA = Path('data/cubic')
DEFAULT_PROTOCOL = DATA / 'meta/step12/protocol_step12.json'
OUT12 = PROJECT / 'reports/step12_20261028/run'
EXT12 = DATA / 'external/step12'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key(path):
    return str(Path(path).resolve()).casefold()


def write_new(path, value):
    path = Path(path).resolve()
    if not any(path == root.resolve() or root.resolve() in path.parents
               for root in (OUT12, EXT12)):
        raise ValueError('Output outside authorized step12 directories')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument('--out', type=Path, default=OUT12)
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Audit source Windows paths locally; use the generated manifest for transfer.')
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    protocol = json.loads(args.protocol.read_text(encoding='utf-8-sig'))
    records = {}
    warnings = []

    def add(path, category, reason, expected_sha256=None, expected_bytes=None):
        path = Path(path).resolve()
        item = records.setdefault(key(path), dict(
            path=str(path), categories=[], reasons=[], expected_sha256=None,
            expected_bytes=None, transfer_relative='drives/' + path.drive[0].upper()
            + '/' + '/'.join(path.parts[1:])))
        if category not in item['categories']:
            item['categories'].append(category)
        if reason not in item['reasons']:
            item['reasons'].append(reason)
        if expected_sha256:
            if item['expected_sha256'] and item['expected_sha256'] != expected_sha256:
                warnings.append(dict(type='conflicting_hash_expectation', path=str(path)))
            item['expected_sha256'] = expected_sha256.lower()
        if expected_bytes is not None:
            item['expected_bytes'] = expected_bytes

    sidecar = args.protocol.with_suffix('.sha256')
    add(sidecar, 'protocol_document', 'Protocol and addendum digest sidecar')
    if sidecar.is_file():
        for line in sidecar.read_text(encoding='utf-8-sig').splitlines():
            match = re.match(r'^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$', line)
            if match:
                add(sidecar.parent / match[2], 'protocol_document',
                    'SHA-256 from protocol_step12.sha256', match[1])
    add(args.protocol, 'protocol_document', 'step12 locked protocol')
    for name in ('handoff_document', 'tuning_spec'):
        spec = protocol[name]
        add(spec['path'], 'protocol_document', name, spec['sha256'])
    add(args.protocol.parent / 'protocol_step12_addendum_A1.md',
        'protocol_document', 'User-provided pre-execution addendum')
    for spec in protocol['inputs']:
        add(spec['path'], 'protocol_input', 'protocol_step12.json inputs',
            spec['sha256'], spec.get('bytes'))

    # Supplemental files are recorded separately: they do not amend the protocol.
    supplemental = [
        (PROJECT / 'configs/sucrose_full_kernel_v1.json', 'cubic_core and pipeline_core read at import'),
        (DATA / 'results/qc_rnaseq_quantified_lines.csv', 'step3_common.load_cubic RNA-seq flowcell/lane covariates'),
        (DATA / 'meta/step3/cubic_leaf_metabolome85_log2.csv', 'step3_common.load_cubic and step5 metabolome1379 read this actual path'),
        (DATA / 'meta/step3/metabolite_mapping_widiv26_cubic85.csv', 'step3_common.load_cubic target mapping'),
        (PROJECT / 'data/optimization_pathways/features.npz', 'step3_common.load_cubic -> pipeline_core.enzyme_names'),
        (PROJECT / 'data/paired653_v1/completed.json', 'pipeline_core.enzyme_names -> Paired653Dataset mandatory integrity audit'),
        (DATA / 'meta/step7/protocol_step7.json', 'step7_common.frozen integrity guard'),
        (DATA / 'meta/step8/protocol_step8.json', 'kernel_common/lc_core locked setup protocol'),
        (DATA / 'meta/step10/protocol_step10.json', 'stage10_runtime integrity context; do not execute old runtime'),
        (DATA / 'meta/step10/protocol_step10_addendum_T2.json', 'stage10_runtime integrity context; do not execute old runtime'),
        (DATA / 'meta/step11/protocol_step11.json', 'r11_runtime integrity context; do not execute old runtime'),
        (PROJECT / 'reports/step8_20261023/kernel/setup/partitions_kernel_random.json', 'G2 locked original random 5-fold partitions'),
        (PROJECT / 'reports/step8_20261023/kernel/setup/partitions_kernel_genetic.json', 'G2 locked original genetic 5-fold partitions'),
        (PROJECT / 'reports/step8_20261023/kernel/setup/seed_acquisition_times_QC_only.csv', 'stage10_data true kernel acquisition dates for L2'),
        (PROJECT / 'reports/step8_20261023/kernel/setup/kernel_pcs.npy', 'stage10_data kernel genetic PCs'),
        (PROJECT / 'reports/step8_20261023/kernel/setup/setup_hashes.json', 'kernel_common.load_setup integrity context'),
        (PROJECT / 'reports/step5_20261010/sucrose/cubic_leaf_injection_metadata.csv', 'stage10_data leaf acquisition metadata'),
        (PROJECT / 'reports/step12_20261028/protocol/compute_estimate_step12.csv', 'G5 reference timing estimate'),
        (DATA / 'meta/step6/step6_common.py', 'Locked ratio label construction, reached through step7_common.frozen'),
    ]
    for path, reason in supplemental:
        add(path, 'supplemental_dependency', reason)
    pairing_audit = PROJECT / 'data/paired653_v1/completed.json'
    if pairing_audit.is_file():
        for name, digest in json.loads(pairing_audit.read_text(encoding='utf-8-sig'))['output_sha256'].items():
            add(pairing_audit.parent / name, 'supplemental_dependency',
                'Paired653Dataset constructor checks every output_sha256 entry', digest)

    # Index file names only. Resolve imports without executing source, including
    # imports nested in functions. Some such helpers are irrelevant to step12;
    # they remain labelled conservative static dependencies.
    index = defaultdict(list)
    command = ['rg', '--files', str(DATA / 'meta'), str(PROJECT), '-g', '*.py',
               '-g', '!node_modules', '-g', '!venv', '-g', '!.venv', '-g', '!run/scripts/**']
    found = subprocess.run(command, check=True, capture_output=True, encoding='utf-8').stdout
    for text in found.splitlines():
        path = Path(text).resolve()
        index[path.stem].append(path)
    preferred = {
        'check_inputs': PROJECT / 'reports/step8_20261023/learning_curve/scripts/check_inputs.py',
        'lc_core': PROJECT / 'reports/step8_20261023/learning_curve/scripts/lc_core.py',
        'gwas_kernel': PROJECT / 'reports/step8_20261023/kernel/scripts/gwas_kernel.py',
        'stage10_runtime': PROJECT / 'reports/step10_20261024/label_cleaning/scripts/stage10_runtime.py',
        'r11_runtime': PROJECT / 'reports/step11_20261025/kernel_loci/scripts/r11_runtime.py',
        'prepare_amp': PROJECT / 'reports/step10_20261024/amp_kernel/scripts/prepare_amp.py',
    }
    queue = [Path(row['path']) for row in records.values() if row['path'].endswith('.py')]
    visited = set()
    imports = []
    external = set()
    while queue:
        path = queue.pop(0)
        if key(path) in visited or not path.is_file():
            continue
        visited.add(key(path))
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split('.')[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split('.')[0]]
            else:
                continue
            for name in names:
                if name in sys.stdlib_module_names or name == '__future__':
                    continue
                sibling = path.parent / (name + '.py')
                candidate = sibling if sibling.is_file() else preferred.get(name)
                possibilities = index.get(name, [])
                if candidate is None and len(possibilities) == 1:
                    candidate = possibilities[0]
                if candidate is not None:
                    add(candidate, 'supplemental_code', f'Static import {name} from {path}:{node.lineno}')
                    imports.append(dict(source=str(path), line=node.lineno, module=name, destination=str(candidate)))
                    queue.append(candidate)
                elif possibilities:
                    warnings.append(dict(type='ambiguous_local_import', source=str(path),
                                         line=node.lineno, module=name,
                                         candidates=[str(p) for p in possibilities]))
                else:
                    external.add(name)

    for row in records.values():
        path = Path(row['path'])
        row['exists'] = path.is_file()
        row['actual_bytes'] = path.stat().st_size if row['exists'] else None
        row['actual_sha256'] = sha256(path) if row['exists'] else None
        row['hash_match'] = (row['actual_sha256'] == row['expected_sha256']
                             if row['expected_sha256'] else None)
        row['size_match'] = (row['actual_bytes'] == row['expected_bytes']
                             if row['expected_bytes'] is not None else None)
        row['status'] = ('missing' if not row['exists'] else
                         'mismatch' if row['hash_match'] is False or row['size_match'] is False else
                         'verified' if row['expected_sha256'] else 'present_current_hash_recorded')
    rows = list(records.values())
    missing = [r['path'] for r in rows if r['status'] == 'missing']
    mismatches = [r for r in rows if r['status'] == 'mismatch']
    frozen = [r for r in rows if 'protocol_input' in r['categories'] or 'protocol_document' in r['categories']]
    input_rows = [r for r in rows if 'protocol_input' in r['categories']]
    warnings.extend([
        dict(type='runtime_adaptation_required', detail='Locked paths are Windows-specific. Map through step12 paths.json without modifying locked files.'),
        dict(type='unsafe_legacy_import_side_effects', detail='stage10_runtime/r11_runtime install audit hooks and create old directories at import; lc_core creates its old cache. Use isolated read-only source reuse with step12 runtime; do not directly import legacy drivers.'),
        dict(type='static_inventory_limit', detail='Supplemental inventory covers discovered local imports and manually traced required data; dynamic helper branches and full old protocol check_inputs may read additional historical files. Runtime read tracing must precede full computation.'),
    ])
    totals = dict(protocol_input_files=len(input_rows),
                  protocol_input_bytes=sum(r['actual_bytes'] or 0 for r in input_rows),
                  protocol_input_expected_bytes=sum(r['expected_bytes'] or 0 for r in input_rows),
                  all_inventory_files=len(rows),
                  all_inventory_bytes=sum(r['actual_bytes'] or 0 for r in rows),
                  supplemental_files=len([r for r in rows if not any(c.startswith('protocol_') for c in r['categories'])]))
    ready = all(r['status'] in ('verified', 'present_current_hash_recorded') for r in frozen)
    manifest = dict(schema_version=1, audited_at=started, protocol=str(args.protocol),
                    protocol_sha256=sha256(args.protocol),
                    audit_script=dict(path=str(Path(__file__).resolve()), sha256=sha256(__file__)),
                    totals=totals, records=rows, import_edges=imports,
                    external_python_import_roots=sorted(external), warnings=warnings)
    audit = dict(audited_at=started, frozen_inputs_and_documents_passed=ready,
                 all_inventory_files_present=not missing,
                 all_expected_hashes_and_sizes_passed=not missing and not mismatches,
                 training_authorized_by_audit=False,
                 execution_readiness='NOT_ASSESSED: G1-G5 and remote environment remain required',
                 totals=totals, missing=missing, mismatches=mismatches, warnings=warnings,
                 optional_plantcaduceus_directory=dict(
                     path='data/cubic/external/step12/plantcaduceus',
                     exists=Path('data/cubic/external/step12/plantcaduceus').is_dir(),
                     required=False))
    destination = args.out
    if any((destination / name).exists() for name in ('input_manifest.json', 'readiness_input_audit.json')):
        destination = args.out / 'logs' / ('input_audit_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f'))
    write_new(destination / 'input_manifest.json', manifest)
    write_new(destination / 'readiness_input_audit.json', audit)
    print(json.dumps(dict(destination=str(destination), totals=totals,
                          frozen_inputs_and_documents_passed=ready, missing=missing,
                          mismatch_count=len(mismatches), static_warning_count=len(warnings)), ensure_ascii=False, indent=2))
    return 0 if ready and not missing and not mismatches else 2


if __name__ == '__main__':
    raise SystemExit(main())
