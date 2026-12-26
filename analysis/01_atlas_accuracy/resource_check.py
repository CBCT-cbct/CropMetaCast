"""Capacity check used by atlas_run.py before it starts model fitting.

atlas_run.py waits until audit()['passed'] is True. The check only reads process
CPU usage; it never changes other processes. A run is allowed when fewer than
three other busy processes (sustained CPU of at least half a core over a
three-second sample) are found. On Linux and macOS the one-minute load average
is used instead.

The original helper also grouped busy processes by the job folder they ran in;
that grouping depended on the folder layout of the analysis computer and is not
included here. The decision rule (fewer than three other busy jobs) is the same.
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'


def _busy_windows(exclude):
    ps = ("$b=@{}; Get-Process | ForEach-Object {if($null -ne $_.CPU){$b[$_.Id]=$_.CPU}}; Start-Sleep -Seconds 3; "
          "$r=@(Get-Process | Where-Object {$_.ProcessName -match '^(python|pythonw|Rscript)$'} | ForEach-Object "
          "{[pscustomobject]@{pid=$_.Id;name=$_.ProcessName;rss=$_.WorkingSet64;delta=if($b.ContainsKey($_.Id)){$_.CPU-$b[$_.Id]}else{0}}}); "
          "ConvertTo-Json -InputObject $r -Compress")
    raw = subprocess.check_output(['powershell', '-NoProfile', '-Command', ps])
    rows = json.loads(raw.decode('utf-8-sig') or '[]')
    return [r for r in rows if r['pid'] not in set(exclude) | {os.getpid()} and (r['delta'] or 0) >= 1.5]


def audit(exclude=()):
    if sys.platform.startswith('win'):
        heavy = _busy_windows(exclude)
        n_busy = len(heavy)
        method = 'Processes with sustained CPU >= half a core over a three-second sample.'
    else:
        load1 = os.getloadavg()[0]
        heavy = []
        n_busy = int(load1)
        method = 'One-minute load average (number of busy cores).'
    record = dict(created_at=datetime.now(timezone.utc).isoformat(), method=method,
                  other_heavy_processes=n_busy, passed=n_busy < 3, heavy_processes=heavy)
    p = OUT / 'audit/resource_before_models.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


if __name__ == '__main__':
    print(json.dumps(audit()))
