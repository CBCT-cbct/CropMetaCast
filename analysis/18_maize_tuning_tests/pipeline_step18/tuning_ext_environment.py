"""Record container versions without touching the step12 run tree."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from datetime import datetime, timezone

BASE = Path('/root/rivermind-data/cubic_step12_20261028')
DEST = BASE / 'tuning_ext'

def main():
    expected_path = BASE / 'run/environment_versions_v4.json'
    expected = json.loads(expected_path.read_text())
    measured = {}
    for name in ('numpy', 'scipy', 'pandas', 'sklearn', 'lightgbm', 'xgboost', 'optuna', 'torch', 'matplotlib'):
        package = 'scikit-learn' if name == 'sklearn' else name
        try:
            measured[name] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            measured[name] = importlib.metadata.version('xgboost-cpu') if name == 'xgboost' else None
    r = subprocess.run([str(BASE/'r_built/bin/Rscript'), '--vanilla', '-e',
        'cat(as.character(getRversion()),"\\n",packageDescription("BGLR")$Version,"\\n",packageDescription("coda")$Version,"\\n",sep="")'],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=DEST)
    for key, val in zip(('R','BGLR','coda'), r.stdout.strip().splitlines()):
        measured[key] = val
    measured.update(hostname=socket.gethostname(), allocated_cpus=len(os.sched_getaffinity(0)), workers=1, python_executable=sys.executable)
    items = {key: {'reference': value, 'container': measured.get(key), 'equal': value == measured.get(key)} for key,value in expected.items()}
    numerical = [k for k in expected if k not in ('hostname','allocated_cpus','workers')]
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS' if all(items[k]['equal'] for k in numerical) else 'MISMATCH',
              'all_items_match': all(v['equal'] for v in items.values()), 'numerical_environment_matches': all(items[k]['equal'] for k in numerical),
              'items': items, 'reference_sha256': hashlib.sha256(expected_path.read_bytes()).hexdigest(),
              'execution_route': 'E1 compute-host existing step12 container', 'wsl_used':False,
              'task_resource_settings': {'processes':1,'max_processes':4,'nice':os.nice(0),'blas_threads':1,'TMPDIR':os.environ['TMPDIR']},
              'metadata_note': 'Host identity and CPU availability are measured, not forced to the historical cluster values. Actual task uses one worker (maximum four).'}
    (DEST/'gates/environment_check.json').write_text(json.dumps(result, indent=2)+'\n')
    (DEST/'environment_versions.json').write_text(json.dumps(measured, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
