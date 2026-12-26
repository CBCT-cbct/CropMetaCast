"""Render the main and supplementary figures from the source tables.

The figure scripts were written for a working folder with this layout:
    figwork/            main-figure scripts, figlib.py and prep_*.py
    figwork/source_tables/   source-data tables (CSV)
    figwork/out/        output PDF/PNG
    sub/                supplementary-figure scripts and sublib.py
This runner builds that layout in a scratch folder from main/, supplementary/ and
source_tables/, runs the scripts and copies the rendered files to <out_dir> (main/ outputs)
and <out_dir>/supplementary (supplementary/ outputs).

Usage:
    python run_figures.py [out_dir] [--only fig2.py figS7.py ...]
The prep_*.py scripts (which rebuild source tables from analysis outputs) are not run.
"""
import os
import sys
import shutil
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def build_layout(work):
    fw = os.path.join(work, 'figwork')
    shutil.copytree(os.path.join(HERE, 'main'), fw)
    shutil.copytree(os.path.join(HERE, 'source_tables'), os.path.join(fw, 'source_tables'))
    os.makedirs(os.path.join(fw, 'out'), exist_ok=True)
    shutil.copytree(os.path.join(HERE, 'supplementary'), os.path.join(work, 'sub'))
    return fw


def main(argv):
    out_dir = os.path.abspath(argv[0]) if argv and not argv[0].startswith('--') else os.path.join(HERE, 'out')
    only = argv[argv.index('--only') + 1:] if '--only' in argv else None
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix='figures_')
    fw = build_layout(work)
    jobs = [('figwork', f) for f in sorted(os.listdir(fw)) if f.startswith('fig') and f.endswith('.py') and f not in ('figlib.py', 'figure_style.py')]
    jobs += [('sub', f) for f in sorted(os.listdir(os.path.join(work, 'sub'))) if f.startswith(('fig', 'lin_')) and f.endswith('.py')]
    if only:
        jobs = [j for j in jobs if j[1] in only]
    status = []
    for sub, f in jobs:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(sub, f)], cwd=work, capture_output=True, text=True)
        status.append((sub + '/' + f, r.returncode, round(time.time() - t0, 1)))
        if r.returncode != 0:
            sys.stderr.write(f'--- {sub}/{f} failed ---\n{r.stderr[-2000:]}\n')
    for root, dest in ((os.path.join(fw, 'out'), out_dir), (os.path.join(work, 'sub', 'out'), os.path.join(out_dir, 'supplementary'))):
        if os.path.isdir(root):
            os.makedirs(dest, exist_ok=True)
            for f in os.listdir(root):
                if f.endswith(('.pdf', '.png', '.svg')) and not f.startswith('_'):
                    shutil.copy2(os.path.join(root, f), dest)
    for s in status:
        print('%-36s rc=%d %6.1fs' % s)
    shutil.rmtree(work, ignore_errors=True)
    return 0 if all(s[1] == 0 for s in status) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
