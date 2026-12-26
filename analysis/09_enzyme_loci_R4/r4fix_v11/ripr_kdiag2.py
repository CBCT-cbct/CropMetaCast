import numpy as np, json, glob
from scipy.stats import spearmanr
K = np.load("/r34hz/ripr_data/K.npy"); X = np.load("/r34hz/ripr_data/X.npy", mmap_mode="r"); X = np.asarray(X)
d = np.diag(K)
E = ((X > 0).mean(0) >= 0.5)
for nm, det in [("X>0 all", (X > 0).sum(1)), ("X>0 expressed pool", (X[:, E] > 0).sum(1)), ("X>1 all", (X > 1).sum(1)), ("X>2 all", (X > 2).sum(1)),
                ("sum X", X.sum(1)), ("X>0.5", (X > 0.5).sum(1))]:
    print(nm, round(float(spearmanr(d, det)[0]), 3))
print("K diag range", d.min().round(3), d.max().round(3), "X range", float(X.min()), float(X.max()))
print("expressed pool genes (X>0 in >=50% of accessions):", int(E.sum()), "n accessions:", X.shape[0])
