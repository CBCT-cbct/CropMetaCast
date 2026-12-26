"""Runtime helper (step17 addendum A2): merge ckpt/kernel_k<k>_nulls.npz (null blocks from segment_kernel_nulls.py) into
ckpt/kernel_k<k>.npz (segment/chromosome units from segment_kernel_run.py, stopped after its unit loop). Checks that the
segment and chromosome units are complete, and that every null block computed by both processes is identical.
The pre-merge checkpoint is kept as ckpt/kernel_k<k>_premerge.npz. Usage: segment_kernel_merge.py <k>."""
import os, sys, json, time, shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
K = int(sys.argv[1])
A_P = OUT / 'ckpt' / f'kernel_k{K}.npz'
B_P = OUT / 'ckpt' / f'kernel_k{K}_nulls.npz'


def main():
    """Fill mode: every entry that is NaN in the main checkpoint and finite in the helper checkpoint is copied; entries
    finite in both must be identical. The main worker (segment_kernel_run.py <k>) is then relaunched; it skips every
    finished unit/block, computes anything still missing and writes done = 1 itself."""
    A = dict(np.load(A_P, allow_pickle=False))
    B = dict(np.load(B_P, allow_pickle=False))
    assert int(B.get('done', 0)) == 1, 'null helper not finished'
    rec = dict(fold=K, time=time.strftime('%Y-%m-%dT%H:%M:%S'), units_complete_before=bool(np.isfinite(A['seg_bestw']).all() and np.isfinite(A['chr_bestw']).all()))
    for key in ('segnull_sse', 'chrnull_sse'):
        assert np.isfinite(B[key]).all(), key
        if key in A:
            a = A[key]
            assert a.shape == B[key].shape, (key, a.shape, B[key].shape)
            both = np.isfinite(a).all(axis=tuple(range(a.ndim - 2, a.ndim)))
            d = float(np.max(np.abs(a[both] - B[key][both]))) if both.any() else 0.0
            rec[f'{key}_overlap_blocks'] = int(both.sum()); rec[f'{key}_overlap_maxdiff'] = d
            assert d == 0.0, (key, d)
            fill = ~np.isfinite(a) & np.isfinite(B[key])
            a[fill] = B[key][fill]
        else:
            rec[f'{key}_overlap_blocks'] = 0; rec[f'{key}_overlap_maxdiff'] = 0.0
            A[key] = B[key].copy()
    A.pop('done', None)
    shutil.copy2(A_P, OUT / 'ckpt' / f'kernel_k{K}_premerge.npz')
    tmp = A_P.with_name(A_P.stem + '.tmp.npz')
    np.savez(tmp, **A)
    os.replace(tmp, A_P)
    with open(OUT / 'logs' / 'kernel_merge.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
