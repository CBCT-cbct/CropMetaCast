"""Cell-by-cell value diff of two SD1 workbooks: prints the number of changed cells per sheet and up to N examples."""
import sys, openpyxl, collections
a = openpyxl.load_workbook(sys.argv[1], read_only=True); b = openpyxl.load_workbook(sys.argv[2], read_only=True)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
assert a.sheetnames == b.sheetnames, (a.sheetnames, b.sheetnames)
tot = 0; per = collections.OrderedDict()
for sh in a.sheetnames:
    ra = list(a[sh].iter_rows(values_only=True)); rb = list(b[sh].iter_rows(values_only=True))
    n = 0; ex = []
    for i in range(max(len(ra), len(rb))):
        x = ra[i] if i < len(ra) else (); y = rb[i] if i < len(rb) else ()
        for j in range(max(len(x), len(y))):
            u = x[j] if j < len(x) else None; v = y[j] if j < len(y) else None
            if u != v:
                n += 1
                if len(ex) < N: ex.append((i + 1, j + 1, u, v))
    if n: per[sh] = (n, ex)
    tot += n
for sh, (n, ex) in per.items():
    print(sh, n)
    for e in ex: print('   ', e)
print('total changed cells', tot)
