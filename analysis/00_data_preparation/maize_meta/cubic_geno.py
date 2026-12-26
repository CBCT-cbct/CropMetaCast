"""Extract a 20-kb grid SNP set from the CUBIC hapmap files (B73 AGPv3.25 coordinates).

For every 20-kb bin, the first biallelic SNP whose genotypes in the reference set (all CUBIC
progeny with leaf GC-MS data) have call rate >= 0.9 and MAF >= 0.05 is kept. Selection uses
genotypes only (no phenotypes). Output: npz with ids (all hapmap lines), marker names,
dosage of the second listed allele (float32, NaN = missing).
"""
import gzip
import os
import sys

import numpy as np

GENO_DIR, OUT, REF_IDS = sys.argv[1], sys.argv[2], sys.argv[3]
BIN = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
ref_ids = set(open(REF_IDS).read().split())

ids, ref_cols = None, None
markers, chrom_pos, dos = [], [], []
stats = {"rows": 0, "candidates": 0, "kept": 0, "nonbiallelic": 0}
for c in range(1, 11):
    path = os.path.join(GENO_DIR, f"chr{c}_female.hmp.gz")
    cur_bin, done_bin = None, False
    with gzip.open(path, "rb") as fh:
        header = fh.readline().rstrip(b"\r\n").split(b"\t")
        names = [h.decode() for h in header[11:]]
        if ids is None:
            ids = names
            ref_cols = np.array([n in ref_ids for n in ids])
        elif names != ids:
            raise ValueError(f"sample order differs in chr{c}")
        for line in fh:
            stats["rows"] += 1
            head = line.split(b"\t", 4)
            pos = int(head[3])
            b = pos // BIN
            if b != cur_bin:
                cur_bin, done_bin = b, False
            if done_bin:
                continue
            alle = head[1].split(b"/")
            if len(alle) != 2 or len(alle[0]) != 1 or len(alle[1]) != 1:
                stats["nonbiallelic"] += 1
                continue
            stats["candidates"] += 1
            gts = np.array(line.rstrip(b"\r\n").split(b"\t")[11:], dtype="S2")
            a1, a2 = alle
            g = np.full(len(gts), np.nan, dtype=np.float32)
            g[gts == a1 + a1] = 0.0
            g[gts == a2 + a2] = 2.0
            g[(gts == a1 + a2) | (gts == a2 + a1)] = 1.0
            r = g[ref_cols]
            ok = np.isfinite(r)
            if ok.mean() < 0.9:
                continue
            p = np.nanmean(r) / 2.0
            if min(p, 1 - p) < 0.05:
                continue
            markers.append(f"{c}_{pos}")
            chrom_pos.append((c, pos))
            dos.append(g)
            done_bin = True
            stats["kept"] += 1
    print(f"chr{c} done; kept so far {stats['kept']}", flush=True)

G = np.vstack(dos).T.astype(np.float32)  # lines x markers
np.savez_compressed(OUT, ids=np.array(ids), marker_names=np.array(markers), G=G,
                    chrom_pos=np.array(chrom_pos, dtype=np.int64), bin_bp=BIN, assembly="B73 AGPv3.25",
                    ref_set_size=int(ref_cols.sum()))
print(stats, G.shape, flush=True)
