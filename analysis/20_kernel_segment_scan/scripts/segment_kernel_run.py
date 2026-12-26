"""Analysis 5 worker (one outer fold k, both schemes): leave-one-segment/chromosome-out GBLUP and two-kernel REML
variance shares, plus circular-shift null blocks. Usage: segment_kernel_run.py <k>.
Model per removal unit R: K_w = (1-w) K_{-R} + w K_R with K_R = Z_R Z_R'/m_R and K_{-R} = (M Kz - m_R K_R)/(M - m_R);
w = 0 is GBLUP without R, w = w0 = m_R/M reproduces Kz (step16 baseline, taken from the gate), w > w0 enriches R.
REML: prior_gblup.EigenREML (intercept, delta on 121-point log grid) on the outer-training rows of each row group.
Output: ckpt/kernel_k<k>.npz (checkpointed per task block)."""
import os, sys, json, time
_T = os.environ.get('R17_THREADS', '1')
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = _T
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'prior_models'))
import numpy as np
import pandas as pd
from pathlib import Path
import prior_core as rc16
sys.path.insert(0, str(rc16.K8S))
import kernel_labels as kl  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
threadpool_limits(int(_T))
pg = rc16.pg

K = int(sys.argv[1])
OUT = Path(HERE).parent
EXTI = Path(r'data/cubic/external/step17/interpretation')
SMOKE = os.environ.get('R17_SMOKE') == '1'
CK = OUT / 'ckpt' / (f'smoke_kernel_k{K}.npz' if SMOKE else f'kernel_k{K}.npz')
W_SEG, W_SEG_EXT = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35), (0.5, 0.7)
W_CHR, W_CHR_EXT = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6), (0.8,)
SCH = rc16.SCHEMES
N_SEG_NULL_USE, N_CHR_NULL_USE = 200, 20   # protocol addendum A1 (runtime)
TG = rc16.TARGETS
NT = len(TG)


def save_ck(z):
    tmp = CK.with_name(CK.stem + '.tmp.npz')
    np.savez(tmp, **z)
    os.replace(tmp, CK)


def log(msg):
    with open(OUT / 'logs' / f'kernel_k{K}.log', 'a', encoding='utf-8') as fh:
        fh.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')


def main():
    t0 = time.time()
    Z = np.load(EXTI / 'Z_std_kernel1327.npy', mmap_mode='r')
    n, M = Z.shape
    Kz = np.load(rc16.BUNDLE, allow_pickle=False)['Kz']
    d8, grm8, parts, ids = rc16.load_kernel_inputs()
    S = pd.read_csv(OUT / 'annotation' / 'kernel_segments.csv')
    NB = np.load(OUT / 'annotation' / 'kernel_null_blocks.npz')
    # fold data and row groups (both schemes)
    G = {}
    base = {}
    for si, sc in enumerate(SCH):
        f_ = parts[sc]['partitions'][K]
        items = []
        gz = np.load(OUT / 'ckpt' / f'gate_kernel_{sc}_{K}.npz')
        for ti, t in enumerate(TG):
            trk, ytr, tek, yte = rc16.fold_data(kl, d8, grm8, t, sc, f_)
            if SMOKE:
                g_ = np.random.default_rng(99 + ti)
                ytr, yte = g_.standard_normal(len(ytr)), g_.standard_normal(len(yte))
            s = rc16.slug(t)
            assert np.array_equal(trk, gz[f'{s}_tr']) and np.array_equal(tek, gz[f'{s}_te'])
            items.append((ti, trk, ytr, tek, yte))
            base[(si, ti)] = dict(pred=gz[f'{s}_pred'], loglik=float(gz[f'{s}_loglik']), yte=yte)
        G[si] = rc16.group_by_rows(items)

    def kern(cols):
        Kr = np.zeros((n, n))
        for j0 in range(0, cols.size, 4000):
            X = np.asarray(Z[:, cols[j0:j0 + 4000]], dtype=np.float64)
            Kr += X @ X.T
        return Kr / cols.size

    def fit_w(KA, KB, w, need_pred=True):
        """REML at one w for every (scheme, target); returns {(si, ti): (loglik, delta, pred or SSE)}."""
        Kw = (1.0 - w) * KA + w * KB if w > 0 else KA
        res = {}
        for si in G:
            for grp in G[si]:
                trk = grp[0][1]
                eg = pg.EigenREML(Kw[np.ix_(trk, trk)])
                for (ti, _, ytr, tek, yte) in grp:
                    f = eg.reml(ytr)
                    pred = f['beta'] + Kw[np.ix_(tek, trk)] @ f['alpha']
                    res[(si, ti)] = (f['loglik'], f['delta'], pred if need_pred else float(np.sum((yte - pred) ** 2)))
        return res

    z = dict(np.load(CK, allow_pickle=False)) if CK.exists() else {}
    def get(name, shape, fill=np.nan, dt=np.float64):
        if name not in z:
            z[name] = np.full(shape, fill, dt)
        return z[name]

    nseg = len(S)
    grid_s = np.array([0.0, -1.0] + list(W_SEG) + list(W_SEG_EXT))        # -1 marks w0
    grid_c = np.array([0.0, -1.0] + list(W_CHR) + list(W_CHR_EXT))
    jobs = [('seg', i) for i in range(nseg)] + [('chr', c) for c in range(10)]
    if SMOKE:
        jobs = [('seg', 0), ('seg', 1), ('chr', 9)]
    for kind, i in jobs:
        if kind == 'seg':
            a, b = int(S.col_start[i]), int(S.col_end[i]); grid, wl, wext = grid_s, W_SEG, W_SEG_EXT; nun = nseg
        else:
            a, b = int(NB['chr_start'][i]), int(NB['chr_start'][i] + NB['chr_len'][i]); grid, wl, wext = grid_c, W_CHR, W_CHR_EXT; nun = 10
        LL = get(f'{kind}_ll', (nun, len(grid), 2, NT)); DL = get(f'{kind}_delta', (nun, len(grid), 2, NT))
        BW = get(f'{kind}_bestw', (nun, 2, NT))
        if np.isfinite(BW[i]).all():
            continue
        cols = np.arange(a, b)
        m = cols.size
        KR = kern(cols)
        Km = (M * Kz - m * KR) / (M - m)
        w0 = m / M
        preds = {}
        for gi, w in enumerate(grid[:2 + len(wl)]):
            if w < 0:
                for key, bb in base.items():
                    LL[i, gi, key[0], key[1]] = bb['loglik']
                continue
            r_ = fit_w(Km, KR, w)
            for key, (ll, dl, pr) in r_.items():
                LL[i, gi, key[0], key[1]] = ll; DL[i, gi, key[0], key[1]] = dl
                preds[(gi, key)] = pr
        # extension when the best w is the base-grid upper edge
        need_ext = [key for key in base if np.nanargmax(LL[i, :2 + len(wl), key[0], key[1]]) == 1 + len(wl)]
        if need_ext:
            for gx, w in enumerate(wext):
                gi = 2 + len(wl) + gx
                r_ = fit_w(Km, KR, w)
                for key, (ll, dl, pr) in r_.items():
                    LL[i, gi, key[0], key[1]] = ll; DL[i, gi, key[0], key[1]] = dl
                    preds[(gi, key)] = pr
        for key, bb in base.items():
            si, ti = key
            s = rc16.slug(TG[ti])
            lim = len(grid) if key in need_ext else 2 + len(wl)
            gbest = int(np.nanargmax(LL[i, :lim, si, ti]))
            BW[i, si, ti] = w0 if gbest == 1 else grid[gbest]
            P0 = get(f'{kind}_pred0_{SCH[si]}_{s}', (nun, len(bb['yte'])), dt=np.float32)
            PB = get(f'{kind}_predbest_{SCH[si]}_{s}', (nun, len(bb['yte'])), dt=np.float32)
            P0[i] = preds[(0, key)]
            PB[i] = bb['pred'] if gbest == 1 else preds[(gbest, key)]
        get(f'{kind}_w0', (nun,))[i] = w0
        save_ck(z)
        log(f'{kind} {i} done ({time.time() - t0:.0f} s)')
    # null blocks: removal only (w = 0)
    sb = NB['seg_blocks'][:3] if SMOKE else NB['seg_blocks'][:N_SEG_NULL_USE]   # addendum A1: first 200 of 500
    SN = get('segnull_sse', (len(sb), 2, NT))
    for r in range(len(sb)):
        if np.isfinite(SN[r]).all():
            continue
        cols = np.arange(sb[r, 0], sb[r, 1]); m = cols.size
        KR = kern(cols)
        r_ = fit_w((M * Kz - m * KR) / (M - m), KR, 0.0, need_pred=False)
        for key, (ll, dl, sse) in r_.items():
            SN[r, key[0], key[1]] = sse
        if (r + 1) % 25 == 0:
            save_ck(z); log(f'segnull {r + 1} ({time.time() - t0:.0f} s)')
    save_ck(z)
    cs = NB['chr_starts'][:, :1] if SMOKE else NB['chr_starts'][:, :N_CHR_NULL_USE]   # addendum A1: first 20 of 50
    CN = get('chrnull_sse', (10, cs.shape[1], 2, NT))
    for c in (range(9, 10) if SMOKE else range(10)):
        m = int(NB['chr_len'][c])
        for r in range(cs.shape[1]):
            if np.isfinite(CN[c, r]).all():
                continue
            cols = (cs[c, r] + np.arange(m)) % M
            KR = kern(np.sort(cols))
            r_ = fit_w((M * Kz - m * KR) / (M - m), KR, 0.0, need_pred=False)
            for key, (ll, dl, sse) in r_.items():
                CN[c, r, key[0], key[1]] = sse
            if (r + 1) % 10 == 0:
                save_ck(z); log(f'chrnull {c} {r + 1} ({time.time() - t0:.0f} s)')
    z['done'] = np.array(1)
    save_ck(z)
    log(f'done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
