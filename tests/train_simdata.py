"""Small simulated population for the train tests (no real data)."""
import numpy as np
import pandas as pd


def simulate(n=90, n_new=15, m=400, q=6, p_t=120, seed=1, missing=True):
    rng = np.random.default_rng(seed)
    # four sub-families of lines -> population structure
    founders = rng.integers(0, 2, size=(8, m)) * 2
    G = np.empty((n, m))
    for i in range(n):
        a, b = rng.choice(8, 2, replace=False) if i % 3 else (i % 8, (i + 1) % 8)
        mask = rng.random(m) < 0.5
        G[i] = np.where(mask, founders[a], founders[b])
        flip = rng.random(m) < 0.05
        G[i, flip] = rng.integers(0, 3, flip.sum())
    G[rng.random(G.shape) < 0.01] = np.nan
    Z = np.nan_to_num(G - np.nanmean(G, 0))
    h2s = np.linspace(0.05, 0.8, q)
    Y = np.empty((n, q))
    T = rng.normal(size=(n, p_t))
    beta_t = rng.normal(size=(m, p_t)) * (rng.random((m, p_t)) < 0.02)
    T += Z @ beta_t * 0.3
    for j in range(q):
        b = rng.normal(size=m) * (rng.random(m) < 0.1)
        g = Z @ b
        g = (g - g.mean()) / (g.std() + 1e-12)
        e = rng.normal(size=n)
        Y[:, j] = np.sqrt(h2s[j]) * g + np.sqrt(1 - h2s[j]) * e + 0.3 * T[:, j] / T[:, j].std() + 5
    new = np.arange(n - n_new, n)
    Y[new] = np.nan
    if missing:
        Y[3, 1] = np.nan
        Y[7, 2] = np.nan
    ids = [f"L{i:03d}" for i in range(n)]
    markers = [f"S{k // 100 + 1}_{(k % 100) * 1000 + 1}" for k in range(m)]
    return ids, markers, G, Y, T, new


def write_csv(tmp, **kw):
    ids, markers, G, Y, T, new = simulate(**kw)
    g = pd.DataFrame(G, index=pd.Index(ids, name="line"), columns=markers)
    g.to_csv(tmp / "geno.csv")
    mets = [f"met{j + 1}" for j in range(Y.shape[1])]
    keep = [i for i in range(len(ids)) if i not in set(new[:5])]   # five new lines absent from the metabolite file
    pd.DataFrame(Y[keep], index=pd.Index([ids[i] for i in keep], name="line"), columns=mets).to_csv(tmp / "met.csv")
    pd.DataFrame(T, index=pd.Index(ids, name="line"), columns=[f"gene{k}" for k in range(T.shape[1])]).to_csv(tmp / "tx.csv")
    return ids, markers, G, Y, T, new
