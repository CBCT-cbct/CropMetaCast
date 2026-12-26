"""Amendment A3: Goodman 282 kernel metabolome (shikimate preprint, 57 metabolites) as an additional blind validation set.

Imports the fixed stage-2 driver validation_populations.py unchanged and uses the fixed feature code; adds only a data reader, the A3 settings
(stage2/a3/a3_settings.json) and the A3 estimand rows. Subcommands (inside lane_exec expectation; /work = node003_lane/tasks/expectation):
  classes          compound names only (no metabolite value is read): fixed atlas name classifier -> a3/expectation_A3_kernel_classes.csv
  runpop POP NP    G282_kernel_GM or G282_kernel_GTM: same steps as validation_populations.cmd_runpop
  estimands        V1, V2 (A0/A1), A1-A0, median Y_T overall (V4) and by class -> out/a3/
"""
import gzip
import json
import re
import sys
import time
import warnings

sys.path.insert(0, '/work/stage2')
import numpy as np
import pandas as pd

import validation_populations as D

A3 = D.S2 / 'a3'
SET, CLS = A3 / 'a3_settings.json', A3 / 'expectation_A3_kernel_classes.csv'
NOTE = D.FRZ / 'POSTFREEZE_A3_g282_kernel.txt'
XL = D.INP / 'shikimate_media-2.xlsx'
OA3 = D.OUT / 'a3'
LIBRX = re.compile(r'^\[(.+?)\]\s+(.+?)\s+\[([0-9.]+)\]\s+Results$')


def clean(lib):
    m = LIBRX.match(lib)
    s = m.group(2) if m else lib
    return re.sub(r'\s+\d+$', '', s).strip()


def met_cols(hdr):
    gi = hdr.index('Genotype')
    mc = [j for j, h in enumerate(hdr) if j > gi and LIBRX.match(h)]
    assert len(mc) == 57, len(mc)
    return gi, mc


def name_map(wb):
    return {str(r[0]).strip(): (str(r[1]).strip() if r[1] is not None else '')
            for r in wb['Metabolites Name'].iter_rows(min_row=2, values_only=True) if r and r[0] is not None}


def cmd_classes():
    """Names only: header row of the value sheet and the name sheet; no value cell is read."""
    import openpyxl
    import expectation_features as F
    F.bind_runtime(str(D.W), None)
    wb = openpyxl.load_workbook(str(XL), read_only=True, data_only=True)
    lib2man = name_map(wb)
    hdr = [str(h).strip() if h is not None else '' for h in next(wb['Relative metabolite level'].iter_rows(max_row=1, values_only=True))]
    wb.close()
    gi, mc = met_cols(hdr)
    rows = []
    for j in mc:
        lab = D.safe_class(F, clean(hdr[j]))
        rows.append(dict(column=j, library_name=hdr[j], class_input=clean(hdr[j]), manuscript_name=lib2man.get(hdr[j], ''),
                         atlas_class=lab, class3=F.class3('atlas', lab)))
    df = pd.DataFrame(rows)
    df.to_csv(CLS, index=False)
    print(len(lib2man), len(mc), df.class3.value_counts().to_dict())


def load_kernel(pop, F, nproc):
    import openpyxl
    need_T = pop.endswith('_GTM')
    wb = openpyxl.load_workbook(str(XL), read_only=True, data_only=True)
    lib2man = name_map(wb)
    rows = list(wb['Relative metabolite level'].iter_rows(values_only=True))
    wb.close()
    hdr = [str(h).strip() if h is not None else '' for h in rows[0]]
    gi, mc = met_cols(hdr)
    cls = pd.read_csv(CLS)
    assert [int(c) for c in cls.column] == mc, 'class table columns differ'
    acc = {}
    for r in rows[1:]:
        if r is None or r[gi] is None or not str(r[gi]).strip():
            continue
        acc.setdefault(D.g282_name(r[gi]), []).append([D.num(r[j]) for j in mc])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Mv = {k: np.nanmean(np.asarray(v, float), 0) for k, v in acc.items()}
    tacc, genes = {}, None
    if need_T:
        with gzip.open(D.INP / 'kremling2018_fpm_allTissues.txt.gz', 'rt') as f:
            genes = f.readline().split()[1:]
            for line in f:
                sp = line.split(maxsplit=1)
                parts = sp[0].split('_')
                if 'Kern' not in parts or parts.index('Kern') > len(parts) - 3:
                    continue
                ti = parts.index('Kern')
                tacc.setdefault(D.g282_name('_'.join(parts[ti + 1:-1])), []).append(np.array(sp[1].split(), np.float64))
    tl = {k: np.mean(v, 0) for k, v in tacc.items()}
    gf = D.hmp_files()
    taxa = [D.g282_name(t) for t in D.hmp_taxa(gf[0])]
    lines, gcols, seen = [], [], set()
    for j, t in enumerate(taxa):
        if t in Mv and (t in tl or not need_T) and t not in seen:
            lines.append(t)
            gcols.append(j)
            seen.add(t)
    gdir = D.OUT / 'valid' / pop / 'geno'
    gdir.mkdir(parents=True, exist_ok=True)
    for p_ in gf[1:]:
        assert [D.g282_name(t) for t in D.hmp_taxa(p_)] == taxa, 'taxa order differs in ' + p_.name
    with D.mp.get_context('fork').Pool(min(nproc, 10)) as pool:
        parts = pool.map(D.hmp_parse, [(str(p_), gcols, str(gdir / f'c{i + 1:02d}.npy')) for i, p_ in enumerate(gf)])
    total = sum(n for _, n, _ in parts)
    sel = D.every_k(total)
    G = np.empty((len(lines), len(sel)), np.float32)
    off = pos = 0
    for path_, n, _ in parts:
        A = np.load(path_)
        s = sel[(sel >= off) & (sel < off + n)] - off
        x = A[s].T.astype(np.float32)
        x[x < 0] = np.nan
        G[:, pos:pos + len(s)] = x
        pos += len(s)
        off += n
    names = [lib2man.get(hdr[j]) or clean(hdr[j]) for j in mc]
    if len(set(names)) < len(names):
        names = [hdr[j] for j in mc]
    Y = np.stack([Mv[l] for l in lines]).astype(float)
    X = np.stack([tl[l] for l in lines]).astype(np.float32) if need_T else None
    info = dict(n_M_rows=sum(len(v) for v in acc.values()), n_M_lines=len(Mv), n_duplicate_lines=sum(len(v) > 1 for v in acc.values()),
                n_T_lines=len(tl), n_G_taxa=len(taxa), n_lines=len(lines), n_metabolites=len(mc),
                snps_read=int(sum(nl for _, _, nl in parts)), snps_pass_qc=int(total), snps_used=int(len(sel)),
                n_genes=len(genes) if genes else 0)
    return dict(ids=lines, names=names, Y=Y, G=G, X=X, genes=genes, x_kind='amp_fpkm' if need_T else None,
                keys=[D.norm(clean(hdr[j])) for j in mc], class_scheme='atlas', class_labels=list(cls.atlas_class.fillna('').astype(str)), info=info)


def cmd_runpop(pop, nproc):
    D.load_frozen()
    assert NOTE.exists(), 'A3 note missing: validation files must not be read'
    st = json.load(open(SET))['populations'][pop]
    import expectation_features as F
    C, Mo = F.bind_runtime(str(D.W), None)
    od = D.OUT / 'valid' / pop
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_kernel(pop, F, nproc)
    G, gq = D.qc_thin(d['G'])
    D.log('A3 loaded', pop=pop, n_lines=len(d['ids']), n_metabolites=len(d['names']), genotype_qc=gq, info=d['info'])
    elig = F.prepare_population(C, pop, d['ids'], d['names'], d['Y'], G, X=d['X'], genes=d['genes'], kind=d['x_kind'], K=None,
                                seed=st['partition_seed'], boot_seed=st['bootstrap_seed'],
                                extra=dict(expectation_population=pop, T_design=st['T_design']))
    md = C.read(C.OUT / 'setup' / pop / 'metadata.json')
    keep = [int(j) for j in md['source_columns']]
    D.jdump(dict(population=pop, eligibility=elig, genotype_qc=gq, info=d['info'], n_lines=len(d['ids']), keys=[d['keys'][j] for j in keep],
                 class_labels=[d['class_labels'][j] for j in keep], class_scheme=d['class_scheme'], t_load=time.time() - t0), od / 'prep.json')
    del d, G
    nt = len(md['targets'])
    chunks = [list(map(int, c)) for c in np.array_split(np.arange(nt), max(1, min(st['n_chunks'], nt)))]
    units = [(pop, f, k, idx) for f in range(5) for k, idx in enumerate(chunks)]
    with D.mp.get_context('fork').Pool(max(1, min(nproc, len(units)))) as pool:
        pool.map(D.run_unit, units, chunksize=1)
    D.merge_chunks(C, pop, chunks)
    pj = json.load(open(od / 'prep.json'))
    rows = F.feature_table(C, Mo, pop, class_scheme=pj['class_scheme'], class_labels=pj['class_labels'], T_design=st['T_design'])
    for r, j, kk in zip(rows, keep, pj['keys']):
        r.update(population=pop, compound_key=kk, source_column=j)
    df = pd.DataFrame(rows)
    df.to_csv(od / f'expectation_valid_{pop}.csv', index=False)
    D.jdump(dict(population=pop, n_lines=pj['n_lines'], n_metabolites=len(df), M_e=float(df.M_e.iloc[0]) if len(df) else None,
                 eligibility=elig, genotype_qc=gq, info=pj['info'], n_units=len(units), seconds=round(time.time() - t0)), od / 'summary.json')
    D.log('A3 valid done', pop=pop, n_rows=len(df), seconds=round(time.time() - t0))


def cmd_estimands():
    frz = D.load_frozen()
    a, c = frz['rule_A1']['a'], frz['rule_A1']['c']
    S = json.load(open(SET))['populations']
    est, Vs = [], []

    def add(pop, estimand, rule, stat, n, value, lohi=(np.nan, np.nan), note=''):
        est.append(dict(population=pop, estimand=estimand, rule=rule, statistic=stat, n=int(n), estimate=float(value),
                        ci_lo=float(lohi[0]), ci_hi=float(lohi[1]), note=note))

    def medboot(y, key):
        rng = np.random.default_rng([D.SEED, key])
        return np.array([np.median(y[rng.integers(0, len(y), len(y))]) for _ in range(D.NBOOT)])

    for pop, st in S.items():
        f = D.OUT / 'valid' / pop / f'expectation_valid_{pop}.csv'
        if not f.exists():
            continue
        k = st['estimand_k']
        dall = pd.read_csv(f)
        dall['pred_A0'], dall['pred_A1'] = dall.E_D, a * dall.E_D + c
        Vs.append(dall)
        d = dall[np.isfinite(dall.E_D) & np.isfinite(dall.Y_G)]
        n = len(d)
        add(pop, 'summary', '', 'n_metabolites_after_QC', len(dall), len(dall))
        if n < 3:
            continue
        for stat, val in (('M_e', d.M_e.iloc[0]), ('median_h2', d.h2.median()), ('median_E_D', d.E_D.median()), ('median_Y_G', d.Y_G.median()),
                          ('median_N', d.N.median())):
            add(pop, 'summary', '', stat, n, val)
        o, p0, p1 = d.Y_G.to_numpy(float), d.pred_A0.to_numpy(float), d.pred_A1.to_numpy(float)
        bt = D.boot(o, {'A0': p0, 'A1': p1}, 7000 + k)
        e0, e1 = D.met(o, p0), D.met(o, p1)
        note = 'descriptive (G282 kernel primary V1/V2 population is G282_kernel_GM)' if pop.endswith('_GTM') else ''
        add(pop, 'V1', 'E_D', 'spearman_rho(E_D, Y_G)', n, e0[0], D.ci(bt['A0'][:, 0]), note)
        for rule, e, b in (('A1', e1, bt['A1']), ('A0', e0, bt['A0'])):
            add(pop, 'V2', rule, 'calibration_slope(obs on pred)', n, e[1], D.ci(b[:, 1]), note)
            add(pop, 'V2', rule, 'median_absolute_error', n, e[2], D.ci(b[:, 2]), note)
            add(pop, 'V2', rule, 'median_bias(pred - obs)', n, e[3], D.ci(b[:, 3]), note)
        dd, bd = e1 - e0, bt['A1'] - bt['A0']
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'slope_difference', n, dd[1], D.ci(bd[:, 1]), note)
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'mae_difference', n, dd[2], D.ci(bd[:, 2]), note)
        dt = dall[np.isfinite(dall.Y_T)] if 'Y_T' in dall.columns else dall.iloc[0:0]
        if st['T_design'] == 'unmatched' and len(dt) >= 3:
            y = dt.Y_T.to_numpy(float)
            add(pop, 'V4', 'B', 'median_Y_T', len(y), np.median(y), D.ci(medboot(y, 8000 + k)), 'Rule B predicts about 0 (unmatched T)')
            for i, cl in enumerate(('primary', 'secondary')):
                yy = dt.Y_T[dt.class3 == cl].to_numpy(float)
                if len(yy):
                    add(pop, 'Y_T_by_class', 'B', f'median_Y_T_{cl}', len(yy), np.median(yy),
                        D.ci(medboot(yy, 8500 + 10 * k + i)) if len(yy) >= 3 else (np.nan, np.nan), 'A3; unmatched T')
    OA3.mkdir(parents=True, exist_ok=True)
    pd.concat(Vs, ignore_index=True).to_csv(OA3 / 'expectation_validation_table_A3_rows.csv', index=False)
    pd.DataFrame(est).to_csv(OA3 / 'expectation_validation_estimands_A3_rows.csv', index=False)
    D.log('A3 estimands done', n_rows=len(est))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'classes':
            cmd_classes()
        elif cmd == 'runpop':
            cmd_runpop(sys.argv[2], int(sys.argv[3]))
        elif cmd == 'estimands':
            cmd_estimands()
        else:
            raise SystemExit('unknown command ' + cmd)
    except Exception as e:
        D.log('A3 FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=D.traceback.format_exc()[-3000:])
        raise
