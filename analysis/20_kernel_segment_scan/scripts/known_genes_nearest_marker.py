"""known_genes_nearest_marker.py -- release v1.1: segment of each curated known gene (Supplementary Table 10c) by the nearest
marker lifted to B73 v5.

segment_kernel_analysis.py assigned a gene to the segment whose v5 range (smallest to largest v5 position of the segment's markers
lifted to the same chromosome) contains the gene's v5 start. In 20 of the 198 segments a few markers lift to distant v5 positions,
so that range is much wider than the segment and three genes (wri1, ask2, gols1) fell into the wrong segment. Here each gene goes
to the segment of the nearest lifted marker on its chromosome; the other 27 genes keep their segment.

Inputs
  --segments   kernel_segments.csv (segment_kernel_prep.py: seg_id, chrom, v3_start, v3_end, v5_start, v5_end)
  --genes      kernel_known_genes_segments.csv (segment_kernel_analysis.py: group, symbol, gene, chrom, v5_pos, seg_id)
  --markers    CUBIC_G_markers_AGPv3.csv (PlantMPA models record, feature_ids/maize; columns marker, chrom_pos)
  --chains     AGPv3_to_B73_RefGen_v4.chain.gz and B73_RefGen_v4_to_Zm-B73-REFERENCE-NAM-5.0.chain.gz (models record,
               resources/maize); markers are lifted AGPv3 -> v4 -> v5 with pyliftover (first hit), as for the segment table
  --out        output CSV (the gene table with seg_id_v10, seg_id = nearest-marker segment, distance to that marker)
A marker belongs to a segment when it lies on the segment's chromosome between v3_start and v3_end; only markers lifted to the same
chromosome are used. The script also checks that the lifted markers reproduce v5_start of every segment.
Marker counts (final review of 2026-12-09, m4): assigned by v3 range, the 90,256 markers of the marker file give 165 more markers
(1-7 in each of 86 segments) than the 90,091 counted in kernel_segments.csv (n_markers), so v5_end and n_v5_mapped of the segment
table are not reproduced for every segment (v5_start 198/198, v5_end 197/198, n_v5_mapped 112/198). The gene assignment does not
rest on single markers: for all 30 genes the segment holding most markers within 1 Mb of the gene is the nearest-marker segment.
"""
import argparse
import numpy as np
import pandas as pd
from pyliftover import LiftOver


def lift(markers, chain34, chain45):
    M = pd.read_csv(markers)
    cp = M.chrom_pos.astype(str).str.strip('[]').str.split(expand=True).astype(int)
    M['chrom'], M['pos3'] = cp[0], cp[1]
    l34, l45 = LiftOver(chain34), LiftOver(chain45)
    c5, p5 = [], []
    for c, p in zip(M.chrom.to_numpy(), M.pos3.to_numpy()):
        a = l34.convert_coordinate(str(c), int(p) - 1)
        b = l45.convert_coordinate(a[0][0], int(a[0][1])) if a else None
        c5.append(b[0][0] if b else None)
        p5.append(b[0][1] + 1 if b else np.nan)
    M['chrom_v5'], M['pos_v5'] = pd.to_numeric(pd.Series(c5), errors='coerce'), p5
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--markers', required=True)
    ap.add_argument('--chains', nargs=2, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    S = pd.read_csv(a.segments, encoding='utf-8-sig')
    G = pd.read_csv(a.genes, encoding='utf-8-sig')
    M = lift(a.markers, *a.chains)
    ok = M.chrom_v5.to_numpy() == M.chrom.to_numpy()
    seg = np.full(len(M), '', dtype=object)
    n_v5_start_equal = 0
    for _, s in S.iterrows():
        b = (M.chrom.to_numpy() == s.chrom) & (M.pos3.to_numpy() >= s.v3_start) & (M.pos3.to_numpy() <= s.v3_end)
        seg[b] = s.seg_id
        if (b & ok).any():
            n_v5_start_equal += int(np.nanmin(M.pos_v5.to_numpy()[b & ok]) == s.v5_start)
    use = ok & (seg != '')
    out = []
    for _, g in G.iterrows():
        m = use & (M.chrom.to_numpy() == g.chrom)
        if not m.any():
            raise SystemExit('no lifted marker on chromosome %s for %s' % (g.chrom, g.symbol))
        d = np.abs(M.pos_v5.to_numpy()[m] - g.v5_pos)
        i = int(np.argmin(d))
        out.append(dict(g.to_dict(), seg_id_v10=g.seg_id, seg_id=seg[m][i], nearest_marker=M.marker.to_numpy()[m][i],
                        distance_bp=int(d[i])))
    R = pd.DataFrame(out)
    R.to_csv(a.out, index=False)
    print('segments whose v5_start is reproduced by the lifted markers: %d of %d' % (n_v5_start_equal, len(S)))
    if n_v5_start_equal != len(S):
        raise SystemExit('the lifted markers do not reproduce v5_start of every segment: check the chain files and the marker table')
    print('genes whose segment changed:', R.loc[R.seg_id != R.seg_id_v10, ['symbol', 'seg_id_v10', 'seg_id', 'distance_bp']].to_dict('records'))


if __name__ == '__main__':
    main()
