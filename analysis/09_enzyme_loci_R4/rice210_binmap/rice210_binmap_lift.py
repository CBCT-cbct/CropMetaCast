"""Rice210 bin positions on IRGSP-1.0 (release v1.1).

Input: Table S2 of Yu et al. (2011, PLoS ONE 6:e17595; 1,619 bins of the same 210 Zhenshan 97 x Minghui 63 RILs, MSU6.1
coordinates) and the MSU6.1 (all.TU) and MSU7 (all.locus_brief_info.7.0) gene tables. A position x on an MSU6.1 chromosome is
moved by the MSU7-minus-MSU6.1 offset interpolated linearly between the starts of the 55,801 loci present on the same
chromosome in both releases.

The analyses used rice210_binmap_yu2011_lifted.csv (shipped, the canonical positions). This script documents the method
and rebuilds the positions for comparison: 1,609 of the 1,619 bins agree exactly; the ten bins on either side of five bin
boundaries (chr02 9.6 Mb, chr04 15.8 Mb, chr05 16.2 Mb, chr10 4.1 Mb, chr11 14.3 Mb) differ by 1.4-210 kb, where the original
lift treated a few anchors of loci rearranged between MSU6.1 and MSU7 differently. One of them (Bin1453) is the lead bin of
a locus (checked below against I3_Rice210_all_loci_binmap.csv). The independent audit of 2026-12-08 lifted the map on its
own (median difference 0, maximum 0.29 Mb, at no lead bin) and reproduced the locus and proximity counts.

Usage: python rice210_binmap_lift.py yu2011_tableS2.xls msu_6.1_TU.gz msu_7.0.txt [shipped_lifted.csv] [loci.csv]
"""
import sys
import numpy as np
import pandas as pd


def read_table_s2(path):
    x = pd.read_excel(path, header=None, skiprows=2).iloc[:, :6]
    x.columns = ['bin_name', 'chr', 'start_Mb', 'stop_Mb', 'size_Mb', 'cM']
    x = x[x.bin_name.astype(str).str.startswith('Bin')].reset_index(drop=True)
    x['bin'] = np.arange(len(x)); x['chrom'] = 'chr' + x.chr.astype(int).astype(str).str.zfill(2)
    x['mid_Mb'] = (x.start_Mb + x.stop_Mb) / 2
    return x


def anchors(tu61, msu7):
    t6 = pd.read_csv(tu61, sep='\t', dtype=str); t7 = pd.read_csv(msu7, sep='\t', dtype=str)
    t6 = t6[t6.chromo.str.match(r'^chr\d+$')].copy(); t7 = t7[t7.chr.str.match(r'^Chr\d+$')].copy()
    t6['c'] = t6.chromo.str.replace('chr', '').astype(int); t7['c'] = t7.chr.str.replace('Chr', '').astype(int)
    t6['p'] = t6[['end5', 'end3']].astype(int).min(axis=1); t7['p'] = t7.start.astype(int)
    g6 = t6.groupby('MSU_locus').agg(c=('c', 'first'), p=('p', 'min')); g7 = t7.groupby('locus').agg(c=('c', 'first'), p=('p', 'min'))
    j = g6.join(g7, lsuffix='6', rsuffix='7', how='inner')
    return j[j.c6 == j.c7]


def lift(bins, A):
    out = bins.copy()
    for col, src in (('start7', 'start_Mb'), ('stop7', 'stop_Mb')):
        y = np.empty(len(out))
        for c, g in A.groupby('c6'):
            g = g.sort_values('p6', kind='mergesort'); idx = np.where(out.chr.astype(int).values == c)[0]
            x = out[src].values[idx] * 1e6
            y[idx] = np.round(x + np.interp(x, g.p6.values, (g.p7 - g.p6).values))
        out[col] = y
    out['mid7'] = (out.start7 + out.stop7) / 2
    return out


if __name__ == '__main__':
    bins = read_table_s2(sys.argv[1]); A = anchors(sys.argv[2], sys.argv[3])
    print('bins', len(bins), 'anchors', len(A))
    L = lift(bins, A); L.to_csv('rice210_binmap_yu2011_lifted_rebuilt.csv', index=False)
    if len(sys.argv) > 4:
        S = pd.read_csv(sys.argv[4])
        d = (L.start7.values - S.start7.values, L.stop7.values - S.stop7.values)
        bad = np.where((np.abs(d[0]) > 0.5) | (np.abs(d[1]) > 0.5))[0]
        print('bins identical', len(L) - len(bad), 'differing', len(bad), 'max |diff| bp', float(max(np.abs(d[0]).max(), np.abs(d[1]).max())))
        print(S.iloc[bad][['bin_name', 'chrom', 'start7', 'stop7']].assign(rebuilt_start7=L.start7.values[bad], rebuilt_stop7=L.stop7.values[bad]).to_string())
        if len(sys.argv) > 5:
            loci = pd.read_csv(sys.argv[5]); lead_cols = [c for c in loci.columns if 'lead_bin' in c and loci[c].dtype.kind in 'iu']
            used = set(np.concatenate([loci[c].values for c in lead_cols])) if lead_cols else set()
            print('differing bins among lead bins of the loci:', sorted(set(bad) & used))
