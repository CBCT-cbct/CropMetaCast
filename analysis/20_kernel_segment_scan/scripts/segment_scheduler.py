"""Runs one stage's worker jobs with at most N concurrent single-thread processes. Usage: segment_scheduler.py <stage> <N>.
Stages: stab (10 jobs), ablate (10 jobs), kernel (5 jobs). Resumable: workers skip checkpointed work."""
import os, sys, json, time, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
STAGE, NW = sys.argv[1], int(sys.argv[2])
SCH = ('random', 'genetic')
if STAGE == 'stab':
    jobs = [('segment_stab_run.py', s, str(k)) for s in SCH for k in range(5)]
elif STAGE == 'ablate':
    jobs = [('segment_ablate_run.py', s, str(k)) for s in SCH for k in range(5)]
elif STAGE == 'kernel':
    jobs = [('segment_kernel_run.py', str(k)) for k in range(5)]
else:
    raise SystemExit(STAGE)
if len(sys.argv) > 3:
    sel = [int(x) for x in sys.argv[3].split(',')]
    jobs = [jobs[i] for i in sel]
    STAGE_TAG = STAGE + '_' + sys.argv[3].replace(',', '')
else:
    STAGE_TAG = STAGE
env = dict(os.environ)
env['R17_THREADS'] = '1'
status = {}
running = {}
logf = OUT / 'logs' / f'sched_{STAGE_TAG}.log'


def log(msg):
    with open(logf, 'a', encoding='utf-8') as fh:
        fh.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')


queue = list(jobs)
log(f'start {len(jobs)} jobs, {NW} workers')
while queue or running:
    while queue and len(running) < NW:
        j = queue.pop(0)
        name = '_'.join(j)
        fo = open(OUT / 'logs' / f'{name}.out.txt', 'a', encoding='utf-8')
        p = subprocess.Popen([sys.executable, str(HERE / j[0]), *j[1:]], env=env, stdout=fo, stderr=subprocess.STDOUT, cwd=str(HERE))
        running[name] = (p, fo, time.time())
        log(f'launch {name} pid {p.pid}')
    time.sleep(10)
    for name in list(running):
        p, fo, t0 = running[name]
        rc = p.poll()
        if rc is not None:
            fo.close()
            status[name] = dict(returncode=rc, seconds=round(time.time() - t0, 1))
            log(f'finish {name} rc {rc} {time.time() - t0:.0f} s')
            del running[name]
    json.dump(dict(stage=STAGE, status=status, running=list(running), queued=['_'.join(j) for j in queue]),
              open(OUT / 'logs' / f'sched_{STAGE_TAG}.json', 'w'), indent=1)
log('all done')
