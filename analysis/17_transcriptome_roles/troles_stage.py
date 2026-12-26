"""Stream a public-only, byte-preserving input archive on the PC; no array loads."""
from pathlib import Path
import hashlib
import json
import tarfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def main():
    files = {}
    def add(source, dest):
        assert source.is_file(), source
        assert 'UNPUB' not in str(dest)
        files[str(dest).replace('\\', '/')] = source
    for task, datasets in [('atlas', ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'Rice210']),
                           ('atlas_ext', ['Canola_RIPR', 'AMP_kernel'])]:
        base = ROOT.parent / task / 'out'
        for ds in datasets:
            for name in ['metadata.json', 'design.json', 'genotype_rows.json', 'Y.npy', 'K.npy', 'X.npy', 'order.npy', 'C.npy', 'G.npy']:
                p = base / 'setup' / ds / name
                if p.is_file():
                    add(p, 'out/setup/' + ds + '/' + name)
            for p in sorted((base / 'results/base').glob(ds + '_random_*.npz')):
                add(p, 'out/results/base/' + p.name)
            add(OUT / 'audit/annotations' / (ds + '.json'), 'out/annotations/' + ds + '.json')
    for p in (ROOT.parent / 'atlas_ext/out/vendor').rglob('*.py'):
        add(p, 'out/vendor/' + str(p.relative_to(ROOT.parent / 'atlas_ext/out/vendor')))
    for name in ['atlas_models.py', 'atlas_properties.py', 'atlas_biology.py']:
        add(ROOT.parent / 'atlas/out/scripts' / name, 'out/source/' + name)
    add(ROOT.parent / 'atlas_ext/out/scripts/atlas_ext_runtime_entry.py', 'out/source/atlas_ext_runtime_entry.py')
    add(ROOT.parent / 'atlas_ext/out/scripts/atlas_feature_adapters.py', 'out/source/atlas_feature_adapters.py')
    add(Path('data/cubic/meta/cubic_core.py'), 'out/source/cubic_core.py')
    add(ROOT.parent / 'atlas/out/setup/genotypes/CUBIC.npy', 'out/inputs/genotypes_CUBIC.npy')
    add(ROOT.parent / 'atlas_ext/out/setup/canola_marker_ids.npy', 'out/inputs/canola_marker_ids.npy')
    for name in ['canola_leaf_mean_native.csv', 'canola_root_mean_native.csv']:
        add(OUT / 'inputs' / name, 'out/inputs/' + name)
    for name in ['amp_lcms_raw.csv', 'amp_missing_e2_ids.json']:
        add(ROOT.parent / 'atlas_ext/out/upload/inputs' / name, 'out/inputs/' + name)
    for p in (OUT / 'reference').iterdir():
        if p.is_file():
            add(p, 'out/reference/' + p.name)
    for name in ['freeze_record.json', 'step0.json', 'deviations.json', 'status.json']:
        add(OUT / name, 'out/' + name)
    records = [{'source': str(p), 'member': d, 'bytes': p.stat().st_size, 'sha256': sha(p)} for d, p in sorted(files.items())]
    record = dict(created_at=datetime.now(timezone.utc).isoformat(),
                  task='20261111-44_ag_gt_roles_r3', public_only=True,
                  numeric_arrays_loaded=False, files=records)
    manifest = OUT / 'audit/staging_manifest.json'
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    add(manifest, 'out/audit/staging_manifest.json')
    archive = ROOT / '.tmp/ag_inputs_r3.tar'
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive, 'w') as tar:
        for dest, p in sorted(files.items()):
            tar.add(p, arcname=dest, recursive=False)
    result = dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
                  members=len(files), manifest_sha256=sha(manifest))
    (OUT / 'audit/staging_archive.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
