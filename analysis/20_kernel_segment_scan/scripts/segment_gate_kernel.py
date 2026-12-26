"""step17 gate GK: reproduce the step16 kernel single-kernel REML GBLUP baseline (9 targets x 2 schemes x 5 folds,
prior_core.fold_data + prior_gblup.gblup_predict on the step16 bundle Kz) within 1e-4 of prior_models_baseline_gate.csv.
Writes ckpt/gate_kernel_<scheme>_<fold>.npz, out/gate_kernel.csv, out/gate_kernel.json."""
import os, sys, json, time
_T = os.environ.get('R17_THREADS', '1')
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = _T
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'prior_models'))
import numpy as np
import pandas as pd
import prior_core as rc16
sys.path.insert(0, str(rc16.K8S))
import kernel_labels as kl  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
threadpool_limits(int(_T))
pg = rc16.pg
OUT = os.path.dirname(HERE)
CK = os.path.join(OUT, 'ckpt')
R16_GATE = sys.argv[1]


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    t0 = time.time()
    d8, grm8, parts, ids = rc16.load_kernel_inputs()
    B = np.load(rc16.BUNDLE, allow_pickle=False)
    Kz = B['Kz']
    assert B['ids'].astype(str).tolist() == ids.tolist()
    for scheme in rc16.SCHEMES:
        for f in range(5):
            fp = os.path.join(CK, f'gate_kernel_{scheme}_{f}.npz')
            if os.path.exists(fp):
                continue
            f_ = parts[scheme]['partitions'][f]
            rec = {}
            for t in rc16.TARGETS:
                trk, ytr, tek, yte = rc16.fold_data(kl, d8, grm8, t, scheme, f_)
                y = np.full(len(ids), np.nan); y[trk] = ytr
                pred, fit = pg.gblup_predict(Kz, y, trk, tek)
                s = rc16.slug(t)
                rec.update({f'{s}_tr': trk, f'{s}_ytr': ytr, f'{s}_te': tek, f'{s}_y': yte, f'{s}_pred': pred,
                            f'{s}_delta': fit['delta'], f'{s}_h2': fit['h2'], f'{s}_loglik': fit['loglik'],
                            f'{s}_edge': fit['edge']})
            np.savez(fp, **rec)
    rows = []
    for scheme in rc16.SCHEMES:
        for t in rc16.TARGETS:
            s = rc16.slug(t)
            y, p = [], []
            for f in range(5):
                zf = np.load(os.path.join(CK, f'gate_kernel_{scheme}_{f}.npz'))
                y.append(zf[f'{s}_y']); p.append(zf[f'{s}_pred'])
            y, p = np.concatenate(y), np.concatenate(p)
            rows.append(dict(scheme=scheme, target=t, R2=r2(y, p), n=len(y)))
    M = pd.DataFrame(rows)
    g16 = pd.read_csv(R16_GATE)[['scheme', 'target', 'R2', 'n']].rename(columns={'R2': 'R2_prior_models', 'n': 'n_prior_models'})
    G = M.merge(g16, on=['scheme', 'target'], how='left')
    G['abs_diff'] = (G.R2 - G.R2_prior_models).abs()
    passed = bool(len(G) == 18 and (G.n == G.n_prior_models).all() and (G.abs_diff <= 1e-4).all())
    G.to_csv(os.path.join(OUT, 'out', 'gate_kernel.csv'), index=False, encoding='utf-8-sig')
    json.dump(dict(gate='GK', rule='|R2_segment - R2_prior_models baseline| <= 1e-4, identical n, 9 kernel targets x 2 schemes',
                   passed=passed, max_abs_diff=float(G.abs_diff.max()), seconds=round(time.time() - t0, 1)),
              open(os.path.join(OUT, 'out', 'gate_kernel.json'), 'w'), indent=1)
    print(G.to_string())
    print('GATE GK PASSED' if passed else 'GATE GK FAILED')


if __name__ == '__main__':
    main()
