"""Freeze record for the step17 track-A protocol: sha256 of the protocol (md, json), every script, label-free annotation
outputs, gate outputs, reference tables, external downloads, imported project modules and the data files they read."""
import os, sys, json, time, re, hashlib, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for ch in iter(lambda: fh.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def rec(paths):
    out = {}
    for p in paths:
        p = Path(p)
        out[str(p)] = dict(sha256=sha(p), bytes=p.stat().st_size) if p.is_file() else 'MISSING'
    return out


def imported_modules():
    code = ("import sys, json; sys.path.insert(0, r'%s'); sys.path.insert(0, r'%s');"
            "import segment_leaf_core, prior_core; sys.path.insert(0, str(prior_core.K8S)); import kernel_labels;"
            "print(json.dumps(sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None) and "
            "(m.__file__[:2].upper() in ('E:', 'F:', 'G:'))})))") % (HERE, HERE / 'prior_models')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=str(HERE))
    return json.loads(r.stdout.strip().splitlines()[-1])


DATA = [r'data/cubic/results/cubic_T_log1pTPM_390lines.npz',
        r'maize_project/reports/step10_20261024/label_cleaning/design/bootstrap_weights_leaf.npy',
        r'maize_project/reports/step8_20261023/kernel/setup/bootstrap_weights_kernel.npy',
        r'maize_project/reports/step8_20261023/kernel/setup/kernel_data.npz',
        r'maize_project/reports/step8_20261023/kernel/setup/grm_kernel.npy',
        r'maize_project/reports/step8_20261023/kernel/setup/partitions_kernel_random.json',
        r'maize_project/reports/step8_20261023/kernel/setup/partitions_kernel_genetic.json',
        r'data/cubic/external/step16/plantcad/prior_models_bundle.npz',
        r'data/cubic/geno/cubic_grid20kb.npz',
        r'data/cubic/external/step17/interpretation/Z_std_kernel1327.npy',
        r'maize_project/reports/step7_20261021/setup/marker_liftover.csv',
        r'maize_project/reports/step5_20261010/sucrose/cubic_leaf_injection_metadata.csv',
        r'maize_project/reports/step11_20261025/kernel_loci/leads_per_fold.csv',
        r'maize_project/reports/step11_20261025/kernel_loci/amp_gwas_leads.csv',
        r'data/cubic/external/step17/annotation/kegg_link_ko_zma.tsv',
        r'data/cubic/external/step17/annotation/kegg_list_ko.tsv',
        r'data/cubic/external/step17/annotation/kegg_info_zma.txt']


def main():
    prot = [OUT / 'protocol' / 'protocol_segment_interpretation.md', OUT / 'protocol' / 'protocol_segment_interpretation.json']
    scripts = sorted(p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.csv') and '__pycache__' not in str(p))
    ann = sorted(p for p in (OUT / 'annotation').iterdir() if p.is_file())
    gates = [OUT / 'out' / f for f in ('gate_leaf.csv', 'gate_leaf.json', 'gate_kernel.csv', 'gate_kernel.json', 'timing_pilot.json')]
    refs = sorted((OUT / 'protocol' / 'reference').iterdir()) + [OUT / 'protocol' / 'reused_code_copies.json']
    mods = imported_modules()
    fr = dict(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              protocol={str(p.name): sha(p) for p in prot},
              statement='Fixed after gates GL and GK passed and before any real-label stability, enrichment, ablation or kernel-segment result was computed.',
              scripts=rec(scripts), annotation=rec(ann), gates=rec(gates), reference=rec(refs),
              imported_modules=rec(mods), data=rec(DATA),
              python=sys.version.split()[0])
    json.dump(fr, open(OUT / 'protocol' / 'freeze_record_segment_interpretation.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    missing = [k for sec in ('scripts', 'annotation', 'gates', 'reference', 'imported_modules', 'data') for k, v in fr[sec].items() if v == 'MISSING']
    print(json.dumps(fr['protocol']), 'n_modules', len(mods), 'missing', missing)


if __name__ == '__main__':
    main()
