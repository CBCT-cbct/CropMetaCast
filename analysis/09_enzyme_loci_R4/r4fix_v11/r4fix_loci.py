# Release v1.1: inputs are read from the folder given by the environment variable R4_INPUT (default: the working folder);
# see analysis/09_enzyme_loci_R4/README_r4fix_v11.md for the list of input files.
import os
# R4 fix: assemble Rice210 in-fold association loci on the published bin map (Yu et al. 2011 PLoS ONE Table S2: 1,619 bins of the
# same 210 RILs, MSU6.1 coordinates lifted to IRGSP-1.0/MSU7 by 55,801 MSU locus anchors).
# Rule (as for HZAU, with bins as intervals): hits P < 1e-6 in an outer training fold; hit bins on the same chromosome chained into
# one locus when the gap between their bin intervals is <= 250 kb; loci supported by >= 3 of 5 folds kept; lead = bin with the
# smallest P (ties: all bins sharing that P form the lead interval; lead_bin = lowest index).
import json, pandas as pd, numpy as np
H = pd.DataFrame(json.load(open('rice210_G_hits.json')))
B = pd.read_csv('rice210_binmap_yu2011_lifted.csv').set_index('bin')
H['chrom'] = H.marker_idx.map(B.chrom); H['bs'] = H.marker_idx.map(B.start7); H['be'] = H.marker_idx.map(B.stop7)
rows = []
for t, g in H.groupby('target_index'):
    for c, gc in g.groupby('chrom'):
        bins = gc.groupby('marker_idx').agg(bs=('bs', 'first'), be=('be', 'first')).sort_values('bs')
        cl = np.zeros(len(bins), int); k = 0; last_end = -1e18
        for i, (b, r) in enumerate(bins.iterrows()):
            if r.bs - last_end > 250_000: k += 1
            cl[i] = k; last_end = max(last_end, r.be)
        bins['cl'] = cl
        gc = gc.merge(bins[['cl']], left_on='marker_idx', right_index=True)
        for k, h in gc.groupby('cl'):
            nf = h.fold.nunique()
            if nf < 3: continue
            pmin = h.p.min(); lead = h[h.p == pmin]
            lb = sorted(lead.marker_idx.unique()); b0 = lb[0]
            rows.append(dict(target_index=int(t), mcode='M%05d' % (t + 1), chrom=c, lead_bin=int(b0), lead_bin_name=B.loc[b0, 'bin_name'],
                             n_tied_bins=len(lb), lead_start=int(round(B.loc[lb, 'start7'].min())), lead_stop=int(round(B.loc[lb, 'stop7'].max())),
                             lead_mid=int(round((B.loc[b0, 'start7'] + B.loc[b0, 'stop7']) / 2)), lead_p=float(pmin),
                             lead_share=float(lead.share.max()), n_folds=int(nf), span_start=int(round(h.bs.min())), span_end=int(round(h.be.max())),
                             n_hits=int(len(h)), n_bins=int(h.marker_idx.nunique()), median_neg_log10_p=float(np.median(-np.log10(h.p)))))
L = pd.DataFrame(rows).sort_values(['target_index', 'lead_p']).reset_index(drop=True)
L.to_csv('I3_Rice210_all_loci_binmap.csv', index=False)
print('loci', len(L), 'targets', L.target_index.nunique(), '| tied lead bins: median', L.n_tied_bins.median(), 'max', L.n_tied_bins.max())
print('lead interval size Mb: median %.3f q90 %.3f max %.3f' % (((L.lead_stop - L.lead_start) / 1e6).median(), ((L.lead_stop - L.lead_start) / 1e6).quantile(.9), ((L.lead_stop - L.lead_start) / 1e6).max()))
I3 = pd.read_csv(os.path.join(os.environ.get('R4_INPUT', '.'), 'I3_Rice210_all_loci.csv'))
print('stored loci', len(I3), 'targets', I3.target_index.nunique())
# per target: same lead p set?
a = I3.groupby('target_index').lead_p.apply(lambda s: sorted(np.round(np.log10(s), 6))); b = L.groupby('target_index').lead_p.apply(lambda s: sorted(np.round(np.log10(s), 6)))
both = a.index.intersection(b.index); same = sum(a[t] == b[t] for t in both)
print('targets in both', len(both), '| identical lead-p sets', same, '| only stored', len(a.index.difference(b.index)), '| only new', len(b.index.difference(a.index)))
print('loci per target: stored', I3.groupby('target_index').size().describe()[['mean','max']].round(2).tolist(), 'new', L.groupby('target_index').size().describe()[['mean','max']].round(2).tolist())
