"""Login-node light extraction and dual-SHA verification; standard library only."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile
from datetime import datetime,timezone

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

root=Path(__file__).resolve().parents[2]
archive=root/'ag_inputs_r3.tar'
expected=sys.argv[1]
assert sha(archive)==expected,'Transport archive SHA mismatch'
with tarfile.open(archive,'r') as tar:
    for m in tar:
        path=(root/m.name).resolve()
        assert root.resolve() in path.parents and m.isfile() and m.name.startswith('out/'),m.name
        tar.extract(m,root)
manifest=json.loads((root/'out/audit/staging_manifest.json').read_text(encoding='utf-8'))
records=[]
for item in manifest['files']:
    p=root/item['member']
    actual=sha(p)
    assert actual==item['sha256'],item['member']
    records.append(dict(member=item['member'],bytes=p.stat().st_size,local_sha256=item['sha256'],remote_sha256=actual,match=True))
result=dict(status='PASS',verified_at=datetime.now(timezone.utc).isoformat(),archive_sha256=expected,
            public_only=True,numeric_arrays_loaded=False,files=records)
(root/'out/audit/upload_dual_sha256.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status='PASS',archive_sha256=expected,files=len(records),numeric_arrays_loaded=False)))
if len(sys.argv)>2:
    overlay=root/'ag_execution_r3.tar.gz'
    assert sha(overlay)==sys.argv[2],'Execution overlay SHA mismatch'
    with tarfile.open(overlay,'r:gz') as tar:
        for m in tar:
            path=(root/m.name).resolve()
            assert root.resolve() in path.parents and m.isfile() and m.name.startswith('out/'),m.name
            tar.extract(m,root)
    freeze=json.loads((root/'out/execution_freeze.json').read_text(encoding='utf-8'))
    for section in ('scripts','source_files','supplemental_files'):
        for relative,expected_hash in freeze[section].items():
            assert sha(root/relative)==expected_hash,relative
    result['execution_overlay_sha256']=sys.argv[2]
    result['execution_files_verified']=sum(len(freeze[s]) for s in ('scripts','source_files','supplemental_files'))
    (root/'out/audit/upload_dual_sha256.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='EXECUTION_PASS',files=result['execution_files_verified'],numeric_arrays_loaded=False)))
