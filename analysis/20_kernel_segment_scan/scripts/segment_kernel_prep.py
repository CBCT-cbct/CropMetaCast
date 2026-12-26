"""step17 analysis 5, label-free preparation: standardised marker matrix (step16 convention, memory-mapped .npy on G:),
~10-Mb segments (equal marker counts within chromosome, target 450 markers), circular-shift null blocks for segments and
chromosomes, segment v3/v5 spans. No metabolite value is read (fold_data is not called here)."""
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = os.environ.get('R17_THREADS', '2')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'prior_models'))
import numpy as np
import pandas as pd
import prior_core as rc16
from pathlib import Path

OUT = Path(HERE).parent
EXTI = Path(r'data/cubic/external/step17/interpretation')
EXTI.mkdir(parents=True, exist_ok=True)
SEG_TARGET = 450
N_SEG_NULL = 500
N_CHR_NULL = 50
SEED = 20261104 + 17


def main():
    t0 = time.time()
    d8, grm8, parts, ids = rc16.load_kernel_inputs()
    B = np.load(rc16.BUNDLE, allow_pickle=False)
    Z, Kz, keep, names, cp, a2 = rc16.build_markers(ids)
    assert np.array_equal(keep, B['keep'])
    kdiff = float(np.max(np.abs(Kz - B['Kz'])))
    np.save(EXTI / 'Z_std_kernel1327.npy', Z)
    M = Z.shape[1]
    chrom = cp[keep, 0].astype(int)
    pos3 = cp[keep, 1].astype(np.int64)
    mnames = names[keep]
    lift = pd.read_csv(rc16.LIFT).set_index('marker')
    lv = lift.reindex(mnames)
    c5 = pd.to_numeric(lv.chrom_v5, errors='coerce').to_numpy()
    p5 = pd.to_numeric(lv.pos_v5, errors='coerce').to_numpy()
    ok5 = (lv.status.to_numpy() == 'mapped') & (c5 == chrom)
    segs = []
    for c in range(1, 11):
        idx = np.flatnonzero(chrom == c)
        assert np.all(np.diff(idx) == 1)
        n_s = max(1, int(round(idx.size / SEG_TARGET)))
        for j, blk in enumerate(np.array_split(idx, n_s)):
            m5 = ok5[blk]
            segs.append(dict(seg_id=f'chr{c}_s{j + 1:02d}', chrom=c, col_start=int(blk[0]), col_end=int(blk[-1] + 1), n_markers=int(blk.size),
                             v3_start=int(pos3[blk[0]]), v3_end=int(pos3[blk[-1]]),
                             v5_start=float(np.nanmin(p5[blk][m5])) if m5.any() else np.nan,
                             v5_end=float(np.nanmax(p5[blk][m5])) if m5.any() else np.nan,
                             n_v5_mapped=int(m5.sum()), w0=blk.size / M))
    S = pd.DataFrame(segs)
    S.to_csv(OUT / 'annotation' / 'kernel_segments.csv', index=False, encoding='utf-8-sig')
    rng = np.random.default_rng(SEED)
    chr_len = np.array([np.sum(chrom == c) for c in range(1, 11)])
    chr_start = np.r_[0, np.cumsum(chr_len)[:-1]]
    # segment-size null blocks: chromosome drawn with probability proportional to its length, start uniform, block inside chromosome
    nb = []
    for r in range(N_SEG_NULL):
        c = int(rng.choice(10, p=chr_len / chr_len.sum()))
        st = int(rng.integers(0, chr_len[c] - SEG_TARGET + 1))
        nb.append((chr_start[c] + st, chr_start[c] + st + SEG_TARGET))
    nb = np.array(nb, dtype=np.int64)
    # chromosome-size null blocks: M_c contiguous columns on the circular genome, entirely outside chromosome c
    cb = np.zeros((10, N_CHR_NULL), dtype=np.int64)
    for c in range(10):
        a, b = chr_start[c], chr_start[c] + chr_len[c]
        m_c = chr_len[c]
        # block [s, s+m_c) (mod M) avoids [a, b) iff s = (b + j) mod M, j = 0..M-2*m_c
        valid = (b + np.arange(0, M - 2 * m_c + 1)) % M
        cb[c] = rng.choice(valid, size=N_CHR_NULL, replace=False)
    np.savez(OUT / 'annotation' / 'kernel_null_blocks.npz', seg_blocks=nb, chr_starts=cb, chr_len=chr_len, chr_start=chr_start,
             seg_target=SEG_TARGET, seed=SEED)
    meta = dict(M=int(M), n_lines=int(Z.shape[0]), Kz_vs_bundle_maxdiff=kdiff, n_segments=int(len(S)),
                seg_size_range=[int(S.n_markers.min()), int(S.n_markers.max())], seg_span_v3_mb_median=float(((S.v3_end - S.v3_start) / 1e6).median()),
                n_seg_null=N_SEG_NULL, n_chr_null=N_CHR_NULL, seed=SEED, Z_file=str(EXTI / 'Z_std_kernel1327.npy'),
                Z_sha256=rc16.sha256f(EXTI / 'Z_std_kernel1327.npy'), seconds=round(time.time() - t0, 1))
    json.dump(meta, open(OUT / 'annotation' / 'kernel_prep.json', 'w'), indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
