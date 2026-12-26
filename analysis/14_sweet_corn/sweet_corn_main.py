"""sweet_corn_main.py -- paper 1: sweet corn kernel panel (Kun Li group; Nat Genet 2025 cohort, files sent by the provider) as an
independent maize population for the predictability expectation. Runs in the lane container (lane key sweet_corn_main;
/work = node003_lane/tasks/sweet_corn_main). The expectation stage-2 driver (stage2/validation_populations.py) and expectation_features are imported unchanged.

  geno NPROC    stream the HapMap (zip) once; diploid calls -> 0 (first allele of the alleles column, homozygous) /
                2 (second allele, homozygous) / 1 (heterozygous) / missing; QC within each analysis set (call >= 0.9,
                MAF >= 0.05; expectation READING rule) and every-k thinning to <= 200,000 SNPs (expectation amendment A2 rule).
  prep          M = Supplementary Table 12 values as given (rank inverse-normal per metabolite), T = TPM as provided
                (x_kind amp_fpkm: log2(x+1) and the AMP expressed-gene filter inside the production runtime), line maps.
  runpop POP NP validation_populations.cmd_runpop logic (prepare_population with protocol QC, production run_base outer random 5-fold x
                inner 3, chunked over targets, merge, REML h2 / M_e / E_D feature table) + per-metabolite r per arm.
  estimands     V1 rho(E_D, Y_G), V2 calibration slope / MAE / bias for A1 and A0, A1 - A0, triage, medians.
  holprep       inputs for the held-out-line design (heldout_sweet_corn.py), G+T+M lines.
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time, math, re, zipfile, hashlib, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, '/work/stage2')
import validation_populations as S                          # noqa: E402  unchanged expectation stage-2 driver (helpers and production CV units)

W = Path('/work')
IN, RAW = W / 'in', W / 'raw'
VOUT = S.OUT / 'valid'
EST = W / 'sweet_corn_main_out'
POPS = {
    'SWEET_GM': dict(lines='sweet corn lines with Supp. Table 12 M and provider SNP genotypes', T_design=None,
                     partition_seed=2026112401, bootstrap_seed=2026112411, n_chunks=16),
    'SWEET_GTM': dict(lines='SWEET_GM lines also in the provider kernel TPM matrix', T_design='same_tissue_different_stage',
                      partition_seed=2026112402, bootstrap_seed=2026112412, n_chunks=16),
}


def log(msg, **kw):
    EST.mkdir(parents=True, exist_ok=True)
    rec = json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(EST / 'sweet_corn_main_log.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


# ------------------------------------------------------------------------------------------------ line names
def std_name(s, kind):
    """Provider names -> panel line ID (C<number>): genotype taxa carry the CNGB resequencing suffix 'C' (C100C -> C100);
    a few lines carry A/B suffixes (expression C10B..C68B, C1A; genotype C1A). The mapping is one-to-one with the CNGB
    line inventory (295 G / 280 T lines) and is checked for uniqueness."""
    s = str(s).strip().strip('"')
    if kind == 'G' and re.fullmatch(r'C\d+C', s):
        s = s[:-1]
    return re.sub(r'^(C\d+)[AB]$', r'\1', s)


def line_sets():
    M = pd.read_csv(IN / 'M_int.csv')
    mids = [std_name(x, 'M') for x in M.columns[5:]]
    with open(IN / 'T_tpm.csv') as f:
        tids = [std_name(x, 'T') for x in f.readline().rstrip('\n').split(',')[1:]]
    gtaxa = json.load(open(IN / 'geno_taxa.json'))
    gids = [std_name(x, 'G') for x in gtaxa]
    for nm, L in (('M', mids), ('T', tids), ('G', gids)):
        assert len(set(L)) == len(L), 'duplicate line IDs after mapping in ' + nm
    gs, ts = set(gids), set(tids)
    GM = [x for x in mids if x in gs]
    GTM = [x for x in GM if x in ts]
    return dict(M=mids, T=tids, G=gids, GM=GM, GTM=GTM)


# ------------------------------------------------------------------------------------------------ genotypes
_P = {}


def _pinit(cols_gm, idx_gtm, nt):
    _P.update(cols=np.asarray(cols_gm, int), gtm=np.asarray(idx_gtm, int), nt=nt)


IUPAC_HET = {ord(k): v for k, v in dict(R=b'AG', Y=b'CT', S=b'CG', W=b'AT', K=b'GT', M=b'AC').items()}


def _qc(code):
    ok = code >= 0
    nv = ok.sum(1)
    p = np.where(ok, code, 0).sum(1) / np.maximum(2.0 * nv, 1)
    return (nv >= S.CALL_MIN * code.shape[1]) & (np.minimum(p, 1 - p) >= S.MAF_MIN)


def _parse(chunk):
    cols, nt = _P['cols'], _P['nt']
    al0, al1, chrom, pos, rest = [], [], [], [], []
    n_read = n_multi = n_irreg = 0
    for ln in chunk.split(b'\n'):
        if not ln:
            continue
        n_read += 1
        p = ln.rstrip(b'\r').split(b'\t', 11)
        a = p[1].split(b'/')
        if len(a) != 2 or len(a[0]) != 1 or len(a[1]) != 1:
            n_multi += 1
            continue
        al0.append(a[0][0]); al1.append(a[1][0]); chrom.append(p[2].decode()); pos.append(int(p[3])); rest.append(p[11])
    B = len(rest)
    if B == 0:
        return None, dict(n_read=n_read, n_multi=n_multi, n_irreg=0)
    L = 3 * nt - 1
    c1 = np.empty((B, nt), np.uint8)
    c2 = np.empty((B, nt), np.uint8)
    reg = np.array([len(r) == L for r in rest])
    if reg.any():
        arr = np.frombuffer(b''.join(r for r, g in zip(rest, reg) if g), np.uint8).reshape(-1, L)
        c1[reg], c2[reg] = arr[:, 0::3], arr[:, 1::3]
    for i in np.flatnonzero(~reg):                    # irregular rows (single-character or other codes): per-field parse
        n_irreg += 1
        f = rest[i].split(b'\t')
        assert len(f) == nt, 'field count %d != %d' % (len(f), nt)
        for j, x in enumerate(f):
            if len(x) >= 2:
                c1[i, j], c2[i, j] = x[0], x[1]
            elif len(x) == 1 and x[0] in IUPAC_HET:
                c1[i, j], c2[i, j] = IUPAC_HET[x[0]]
            elif len(x) == 1:
                c1[i, j] = c2[i, j] = x[0]
            else:
                c1[i, j] = c2[i, j] = 78
    c1, c2 = c1[:, cols], c2[:, cols]
    A0 = np.asarray(al0, np.uint8)[:, None]
    A1 = np.asarray(al1, np.uint8)[:, None]
    code = np.full(c1.shape, -1, np.int8)
    code[(c1 == A0) & (c2 == A0)] = 0
    code[(c1 == A1) & (c2 == A1)] = 2
    code[((c1 == A0) & (c2 == A1)) | ((c1 == A1) & (c2 == A0))] = 1
    pg, pt = _qc(code), _qc(code[:, _P['gtm']])
    keep = pg | pt
    nh = int((code == 1).sum()); nc = int((code >= 0).sum())
    return (code[keep], pg[keep], pt[keep], np.asarray(chrom)[keep], np.asarray(pos)[keep]), \
        dict(n_read=n_read, n_multi=n_multi, n_irreg=n_irreg, n_biallelic=B, n_pass_gm=int(pg.sum()), n_pass_gtm=int(pt.sum()),
             n_het_calls=nh, n_called=nc, n_cells=int(code.size))


def cmd_geno(nproc):
    zp = RAW / 'geno.zip'
    z = zipfile.ZipFile(zp)
    info = z.infolist()[0]
    t0 = time.time()
    with z.open(info) as fh:
        hdr = fh.readline().decode().rstrip('\r\n').split('\t')
    taxa = hdr[11:]
    json.dump(taxa, open(IN / 'geno_taxa.json', 'w'))
    L = line_sets()
    gpos = {g: k for k, g in enumerate(L['G'])}
    cols_gm = [gpos[x] for x in L['GM']]
    idx_gtm = [L['GM'].index(x) for x in L['GTM']]
    log('geno start', member=info.filename, bytes=info.file_size, n_taxa=len(taxa), n_GM=len(cols_gm), n_GTM=len(idx_gtm))

    def chunks():
        with z.open(info) as fh:
            fh.readline()
            tail = b''
            while True:
                b = fh.read(48 << 20)
                if not b:
                    if tail:
                        yield tail
                    return
                b = tail + b
                k = b.rfind(b'\n')
                tail = b[k + 1:]
                yield b[:k + 1]
    parts, tot = [], {}
    with mp.get_context('fork').Pool(nproc, initializer=_pinit, initargs=(cols_gm, idx_gtm, len(taxa))) as pool:
        for k, (res, st) in enumerate(pool.imap(_parse, chunks(), chunksize=1)):
            for a, v in st.items():
                tot[a] = tot.get(a, 0) + v
            if res is not None:
                parts.append(res)
            if k % 20 == 0:
                log('geno progress', chunk=k, wall=round(time.time() - t0), **{a: tot.get(a) for a in ('n_read', 'n_pass_gm', 'n_pass_gtm')})
    code = np.concatenate([p[0] for p in parts])
    pg = np.concatenate([p[1] for p in parts])
    pt = np.concatenate([p[2] for p in parts])
    chrom = np.concatenate([p[3] for p in parts])
    pos = np.concatenate([p[4] for p in parts])
    del parts
    qc = dict(tot, het_call_fraction=tot['n_het_calls'] / max(tot['n_called'], 1), call_rate=tot['n_called'] / max(tot['n_cells'], 1),
              seconds=round(time.time() - t0), chromosomes=sorted(set(chrom.tolist()), key=lambda x: (len(x), x)))
    for nm, flag, sub in (('GM', pg, np.arange(len(cols_gm))), ('GTM', pt, np.asarray(idx_gtm))):
        idx = np.flatnonzero(flag)
        sel = idx[S.every_k(len(idx))]
        G = code[sel][:, sub].T.astype(np.float32)
        G[G < 0] = np.nan
        np.save(IN / f'G_{nm}.npy', G)
        np.savez_compressed(IN / f'G_{nm}_markers.npz', chrom=chrom[sel], pos=pos[sel])
        qc[nm] = dict(n_lines=int(G.shape[0]), markers_pass_qc=int(len(idx)), markers_used=int(len(sel)), k=int(max(1, math.ceil(len(idx) / S.GENO_MAX))),
                      missing_fraction_used=float(np.isnan(G).mean()),
                      per_chromosome_used={c: int((chrom[sel] == c).sum()) for c in qc['chromosomes']})
    json.dump(qc, open(IN / 'geno_qc.json', 'w'), indent=1)
    log('geno done', **{k: v for k, v in qc.items() if k in ('n_read', 'n_biallelic', 'seconds')}, GM=qc['GM']['markers_used'], GTM=qc['GTM']['markers_used'])


# ------------------------------------------------------------------------------------------------ phenotypes / expression
def cmd_prep():
    L = line_sets()
    M = pd.read_csv(IN / 'M_int.csv')
    M.columns = list(M.columns[:5]) + [std_name(x, 'M') for x in M.columns[5:]]
    names = [f'{p}|{rt}|{n}' for p, rt, n in zip(M.platform, M.rt, M.name)]
    import expectation_features as F
    F.bind_runtime(str(W), None)
    cls = [S.safe_class(F, n) for n in M.name.astype(str)]
    T = pd.read_csv(IN / 'T_tpm.csv', index_col=0)
    T.columns = [std_name(x, 'T') for x in T.columns]
    for pop, lines in (('SWEET_GM', L['GM']), ('SWEET_GTM', L['GTM'])):
        Y = M[lines].to_numpy(float).T
        arrays = dict(ids=np.asarray(lines), names=np.asarray(names), Y=Y, src_class=M['class'].astype(str).str.strip().to_numpy(),
                      class_labels=np.asarray(cls), platform=M.platform.to_numpy())
        if pop == 'SWEET_GTM':
            arrays['X'] = T[lines].to_numpy(np.float32).T
            arrays['genes'] = np.asarray(T.index.astype(str))
        np.savez(IN / f'pop_{pop}.npz', **arrays)
    rec = dict(n_M_lines=len(L['M']), n_T_lines=len(L['T']), n_G_lines=len(L['G']), n_GM=len(L['GM']), n_GTM=len(L['GTM']),
               n_GT=len(set(L['G']) & set(L['T'])), n_TM=len(set(L['T']) & set(L['M'])), M_not_G=sorted(set(L['M']) - set(L['G'])),
               M_not_T=len(set(L['M']) - set(L['T'])), n_metabolites=len(names), n_genes=int(T.shape[0]),
               platform_counts=M.platform.value_counts().to_dict(),
               renamed_T=sum(1 for x in open(IN / 'T_tpm.csv').readline().strip().split(',')[1:] if std_name(x, 'T') != x.strip('"')),
               renamed_G=[x for x in json.load(open(IN / 'geno_taxa.json')) if std_name(x, 'G') != x and not re.fullmatch(r'C\d+C', x)])
    json.dump(dict(rec, lines=L), open(IN / 'line_map.json', 'w'), indent=1)
    log('prep done', **{k: v for k, v in rec.items() if k != 'lines'})


def load_pop(pop):
    z = np.load(IN / f'pop_{pop}.npz', allow_pickle=True)
    G = np.load(IN / f'G_{pop.split("_")[1]}.npy')
    qc = json.load(open(IN / 'geno_qc.json'))[pop.split('_')[1]]
    has_T = 'X' in z.files
    names = [str(x) for x in z['names']]
    return dict(ids=[str(x) for x in z['ids']], names=names, Y=z['Y'], G=G, X=z['X'] if has_T else None,
                genes=[str(g) for g in z['genes']] if has_T else None, x_kind='amp_fpkm' if has_T else None,
                keys=[S.norm(n.split('|', 2)[2]) for n in names], class_scheme='atlas', class_labels=[str(x) for x in z['class_labels']],
                src_class=[str(x) for x in z['src_class']], info=dict(geno_qc=qc, n_lines=len(z['ids'])))


# ------------------------------------------------------------------------------------------------ expectation production CV (runpop)
def cmd_runpop(pop, nproc):
    S.load_frozen()                                     # locked rule file must equal its pre-specified hash
    st = POPS[pop]
    import expectation_features as F
    C, Mo = F.bind_runtime(str(W), None)
    od = VOUT / pop
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_pop(pop)
    G, gq = S.qc_thin(d['G'])                           # QC/thinning already applied per set in geno; no-op check here
    log('loaded', pop=pop, n_lines=len(d['ids']), n_metabolites=len(d['names']), genotype_qc=gq)
    elig = F.prepare_population(C, pop, d['ids'], d['names'], d['Y'], G, X=d['X'], genes=d['genes'], kind=d['x_kind'], K=None,
                                seed=st['partition_seed'], boot_seed=st['bootstrap_seed'], extra=dict(expectation_population=pop, T_design=st['T_design']))
    md = C.read(C.OUT / 'setup' / pop / 'metadata.json')
    keep = [int(j) for j in md['source_columns']]
    S.jdump(dict(population=pop, eligibility=elig, genotype_qc=gq, info=d['info'], n_lines=len(d['ids']), keys=[d['keys'][j] for j in keep],
                 class_labels=[d['class_labels'][j] for j in keep], src_class=[d['src_class'][j] for j in keep], class_scheme=d['class_scheme'],
                 t_load=time.time() - t0), od / 'prep.json')
    del d, G
    nt = len(md['targets'])
    chunks = [list(map(int, c)) for c in np.array_split(np.arange(nt), max(1, min(st['n_chunks'], nt)))]
    units = [(pop, f, k, idx) for f in range(5) for k, idx in enumerate(chunks)]
    t1 = time.time()
    with mp.get_context('fork').Pool(max(1, min(nproc, len(units)))) as pool:
        done = pool.map(S.run_unit, units, chunksize=1)
    log('cv units done', pop=pop, n_units=len(units), seconds=round(time.time() - t1),
        slowest=max((u[3] for u in done if u[3] != 'cached'), default=0))
    S.merge_chunks(C, pop, chunks)
    pj = json.load(open(od / 'prep.json'))
    rows = F.feature_table(C, Mo, pop, class_scheme=pj['class_scheme'], class_labels=pj['class_labels'], T_design=st['T_design'])
    _, agg = F.aggregate(C, pop)
    for j, (r, src, kk, sc) in enumerate(zip(rows, keep, pj['keys'], pj['src_class'])):
        r.update(population=pop, compound_key=kk, source_column=src, source_class=sc)
        for a, P in agg['pred'].items():
            y, p = agg['y'][j], P[j]
            m = np.isfinite(y) & np.isfinite(p)
            if m.sum() >= 10 and np.std(y[m]) > 1e-12:                 # constant prediction: r = 0 (Methods)
                r['r_' + a] = float(np.corrcoef(y[m], p[m])[0, 1]) if np.std(p[m]) > 1e-12 else 0.0
            else:
                r['r_' + a] = np.nan
    df = pd.DataFrame(rows)
    df.to_csv(od / f'expectation_valid_{pop}.csv', index=False)
    S.jdump(dict(population=pop, n_lines=pj['n_lines'], n_metabolites=len(df), M_e=float(df.M_e.iloc[0]) if len(df) else None,
                 eligibility=elig, genotype_qc=gq, n_units=len(units), seconds=round(time.time() - t0)), od / 'summary.json')
    log('valid done', pop=pop, n_rows=len(df), seconds=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ estimands
def topmask(E, q):
    k = int(np.ceil(q * len(E)))
    m = np.zeros(len(E), bool)
    m[np.argsort(-E, kind='stable')[:k]] = True
    return m


def auc(score, lab):
    from scipy.stats import rankdata
    n1 = int(lab.sum()); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    R = rankdata(score)
    return float((R[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_estimands():
    frz = S.load_frozen()
    a, c = frz['rule_A1']['a'], frz['rule_A1']['c']
    est, tabs = [], []

    def add(pop, estimand, rule, stat, n, value, lohi=(np.nan, np.nan), note=''):
        est.append(dict(population=pop, estimand=estimand, rule=rule, statistic=stat, n=int(n), estimate=float(value),
                        ci_lo=float(lohi[0]), ci_hi=float(lohi[1]), note=note))
    for k, pop in enumerate(POPS):
        p = VOUT / pop / f'expectation_valid_{pop}.csv'
        if not p.exists():
            continue
        V = pd.read_csv(p)
        V['pred_A0'], V['pred_A1'] = V.E_D, a * V.E_D + c
        tabs.append(V)
        d = V[np.isfinite(V.E_D) & np.isfinite(V.Y_G)]
        n = len(d)
        add(pop, 'summary', '', 'n_metabolites_after_QC', len(V), len(V))
        for stat, val in (('M_e', d.M_e.iloc[0]), ('median_h2', d.h2.median()), ('median_E_D', d.E_D.median()), ('median_Y_G', d.Y_G.median()),
                          ('median_N', d.N.median()), ('median_r_G', d.r_G.median()), ('share_h2_at_grid_edge', d.h2_at_grid_edge.mean())):
            add(pop, 'summary', '', stat, n, val)
        o, p0, p1 = d.Y_G.to_numpy(float), d.pred_A0.to_numpy(float), d.pred_A1.to_numpy(float)
        bt = S.boot(o, {'A0': p0, 'A1': p1}, 24000 + k)
        e0, e1 = S.met(o, p0), S.met(o, p1)
        add(pop, 'V1', 'E_D', 'spearman_rho(E_D, Y_G)', n, e0[0], S.ci(bt['A0'][:, 0]))
        for rule, e, b in (('A1', e1, bt['A1']), ('A0', e0, bt['A0'])):
            add(pop, 'V2', rule, 'calibration_slope(obs on pred)', n, e[1], S.ci(b[:, 1]))
            add(pop, 'V2', rule, 'median_absolute_error', n, e[2], S.ci(b[:, 2]))
            add(pop, 'V2', rule, 'median_bias(pred - obs)', n, e[3], S.ci(b[:, 3]))
        dd, bd = e1 - e0, bt['A1'] - bt['A0']
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'slope_difference', n, dd[1], S.ci(bd[:, 1]))
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'mae_difference', n, dd[2], S.ci(bd[:, 2]))
        # triage (practical-value definitions): top 25 % by E_D, share with r >= 0.3; AUC of E_D for r >= 0.3; E_D >= 0.20 rule
        E, r = d.E_D.to_numpy(float), d.r_G.to_numpy(float)
        ok = np.isfinite(r)
        E, r = E[ok], r[ok]
        hit = r >= 0.3
        m = topmask(E, 0.25)
        rng = np.random.default_rng([S.SEED, 25000 + k])
        bs = []
        for _ in range(S.NBOOT):
            i = rng.integers(0, len(E), len(E))
            mm = topmask(E[i], 0.25)
            bs.append([hit[i][mm].mean(), hit[i].mean(), auc(E[i], hit[i])])
        bs = np.array(bs)
        add(pop, 'triage', 'E_D', 'share_r_ge_0.3_top25pct_E_D', int(m.sum()), hit[m].mean(), S.ci(bs[:, 0]))
        add(pop, 'triage', 'E_D', 'share_r_ge_0.3_all', len(E), hit.mean(), S.ci(bs[:, 1]))
        add(pop, 'triage', 'E_D', 'AUC(E_D, r>=0.3)', len(E), auc(E, hit), S.ci(bs[:, 2]))
        sel = E >= 0.20
        add(pop, 'triage', 'E_D>=0.20', 'n_metabolites', len(E), sel.sum())
        if sel.any():
            add(pop, 'triage', 'E_D>=0.20', 'median_r_G_selected', int(sel.sum()), np.median(r[sel]))
        if 'r_T' in V.columns:
            for arm in ('T', 'GT'):
                x = V['r_' + arm].to_numpy(float); x = x[np.isfinite(x)]
                R = V['R2_' + arm].to_numpy(float); R = R[np.isfinite(R)]
                bm = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(S.NBOOT)])
                add(pop, 'T_arms', arm, 'median_r_' + arm, len(x), np.median(x), S.ci(bm))
                add(pop, 'T_arms', arm, 'median_R2_' + arm, len(R), np.median(R))
            y = V.Y_T.to_numpy(float); y = y[np.isfinite(y)]
            bm = np.array([np.median(y[rng.integers(0, len(y), len(y))]) for _ in range(S.NBOOT)])
            add(pop, 'T_arms', 'GT-G', 'median_Y_T(R2_GT - R2_G)', len(y), np.median(y), S.ci(bm))
            dr = (V.r_GT - V.r_G).to_numpy(float); dr = dr[np.isfinite(dr)]
            bm = np.array([np.median(dr[rng.integers(0, len(dr), len(dr))]) for _ in range(S.NBOOT)])
            add(pop, 'T_arms', 'GT-G', 'median_r_GT_minus_r_G', len(dr), np.median(dr), S.ci(bm))
            add(pop, 'T_arms', 'GT-G', 'share_metabolites_r_GT_gt_r_G', len(dr), (dr > 0).mean())
            for plat in ('GC-MS', 'LC-MS'):
                q = V[V.compound.astype(str).str.startswith(plat)]
                add(pop, 'by_platform', plat, 'median_r_G', len(q), q.r_G.median())
                add(pop, 'by_platform', plat, 'median_r_GT_minus_r_G', len(q), (q.r_GT - q.r_G).median())
    EST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(est).to_csv(EST / 'sweet_corn_main_expectation_estimands.csv', index=False)
    if tabs:
        pd.concat(tabs, ignore_index=True).to_csv(EST / 'sweet_corn_main_expectation_validation_table.csv', index=False)
    log('estimands done', n_rows=len(est))


# ------------------------------------------------------------------------------------------------ inputs of the held-out design
def cmd_holprep():
    import expectation_features as F
    C, _ = F.bind_runtime(str(W), None)
    md = C.read(C.OUT / 'setup' / 'SWEET_GTM' / 'metadata.json') if (C.OUT / 'setup' / 'SWEET_GTM' / 'metadata.json').exists() else None
    d = load_pop('SWEET_GTM')
    Y = np.asarray(d['Y'], float)
    with np.errstate(invalid='ignore'):
        keep = ((1 - np.isfinite(Y).mean(0)) <= 0.20 + 1e-12) & (np.nanvar(Y, axis=0) > 0)   # expectation protocol QC (same as prepare_population)
    cols = np.flatnonzero(keep)
    if md is not None:
        assert [int(j) for j in md['source_columns']] == cols.tolist(), 'hol QC differs from runpop QC'
    np.save(IN / 'hol_Y.npy', Y[:, cols])
    np.save(IN / 'hol_G.npy', d['G'])
    np.save(IN / 'hol_Tlog2.npy', np.log2(np.asarray(d['X'], np.float64) + 1).astype(np.float32))
    json.dump(dict(ids=d['ids'], targets=[f'M{i + 1:05d}' for i in range(len(cols))], compounds=[d['names'][j] for j in cols],
                   source_columns=cols.tolist()), open(IN / 'hol_meta.json', 'w'))
    log('holprep done', n_lines=len(d['ids']), n_targets=len(cols), n_genes=int(d['X'].shape[1]))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'geno':
            cmd_geno(int(sys.argv[2]))
        elif cmd == 'prep':
            cmd_prep()
        elif cmd == 'runpop':
            cmd_runpop(sys.argv[2], int(sys.argv[3]))
        elif cmd == 'estimands':
            cmd_estimands()
        elif cmd == 'holprep':
            cmd_holprep()
        else:
            raise SystemExit('unknown command ' + cmd)
    except Exception as e:
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        sys.exit(1)
