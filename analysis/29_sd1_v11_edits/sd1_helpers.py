def find_sub(ws, code):
    for row in ws.iter_rows(min_col=1, max_col=1):
        c = row[0]
        if isinstance(c.value, str) and re.match(re.escape(code) + r' \| ', c.value):
            t = c.row
            h = t + 1
            while isinstance(ws.cell(h, 1).value, str) and ws.cell(h, 1).value.startswith('Source'):
                h += 1
            hdr = []
            j = 1
            while ws.cell(h, j).value is not None:
                hdr.append(ws.cell(h, j).value); j += 1
            data = []
            k = h + 1
            while k <= ws.max_row and any(ws.cell(k, j).value is not None for j in range(1, len(hdr) + 1)):
                data.append(k); k += 1
            return t, h, hdr, data
    raise KeyError(code)

def setv(ws, r, c, new, old=None, why=''):
    cur = ws.cell(r, c).value
    if old is not None and cur != old:
        raise SystemExit(f'{ws.title}!{ws.cell(r, c).coordinate}: expected {old!r}, found {cur!r}')
    ws.cell(r, c).value = new
    LOG.append(dict(sheet=ws.title, cell=ws.cell(r, c).coordinate, old=cur, new=new, why=why))

def replace_in(ws, r, c, old_sub, new_sub, why=''):
    cur = ws.cell(r, c).value
    if not isinstance(cur, str) or cur.count(old_sub) != 1:
        raise SystemExit(f'{ws.title}!{ws.cell(r, c).coordinate}: substring not found once: {old_sub[:80]!r}')
    setv(ws, r, c, cur.replace(old_sub, new_sub), why=why)

def col(hdr, name):
    return hdr.index(name) + 1

def title_n(ws, t, n_new):
    cur = ws.cell(t, 1).value
    m = re.search(r'\(n = (\d+) rows\)', cur)
    setv(ws, t, 1, cur[:m.start()] + f'(n = {n_new} rows)' + cur[m.end():], why='row count in title')

# ---------------------------------------------------------------- inputs from v1.1 tables
def read_sub(code_sheet, code):
    ws = wb[code_sheet]; t, h, hdr, data = find_sub(ws, code)
    return pd.DataFrame([[ws.cell(r, j).value for j in range(1, len(hdr) + 1)] for r in data], columns=hdr)
