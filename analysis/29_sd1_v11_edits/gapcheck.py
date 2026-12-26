"""Check that the cells changed between two SD1 workbooks are exactly the cells in a stage log (and with the logged values).
usage: gapcheck.py cache NAME ... | gapcheck.py compare A B LOG"""
import sys, os, json, pickle, time, openpyxl
from openpyxl.utils import get_column_letter
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('SD1_OUT', os.path.join(HERE, 'out')); C = os.environ.get('SD1_CACHE', os.path.join(HERE, 'cache'))
def load(name):
    p = os.path.join(C, name + '.pkl')
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    t = time.time(); wb = openpyxl.load_workbook(os.path.join(OUT, name + '.xlsx'), read_only=True)
    d = {}
    for sh in wb.sheetnames:
        for i, row in enumerate(wb[sh].iter_rows(values_only=True), 1):
            for j, v in enumerate(row, 1):
                if v is not None: d[(sh, get_column_letter(j) + str(i))] = v
    pickle.dump((wb.sheetnames, d), open(p, 'wb')); print(name, 'cached', len(d), 'cells', round(time.time() - t, 1), 's')
    return wb.sheetnames, d
if sys.argv[1] == 'cache':
    for n in sys.argv[2:]: load(n)
else:
    (sa, a), (sb, b) = load(sys.argv[2]), load(sys.argv[3])
    log = json.load(open(os.path.join(OUT, sys.argv[4]), encoding='utf-8'))
    assert sa == sb, 'sheet lists differ'
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    logged = {}
    for e in log: logged[(e['sheet'], e['cell'])] = e
    unlogged = sorted(changed - set(logged)); notchanged = sorted(set(logged) - changed)
    badnew = [k for k in changed & set(logged) if b.get(k) != logged[k]['new']]
    badold = [k for k in changed & set(logged) if a.get(k) != logged[k]['old']]
    print(sys.argv[2], '->', sys.argv[3], '| changed', len(changed), '| log entries', len(log), 'unique cells', len(logged))
    print('changed but not logged', len(unlogged), unlogged[:10])
    print('logged but unchanged', len(notchanged), [(k, logged[k]['old'], logged[k]['new']) for k in notchanged[:10]])
    print('new value differs from log', len(badnew), badnew[:10]); print('old value differs from log', len(badold), badold[:10])
