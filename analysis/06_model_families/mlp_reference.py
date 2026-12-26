"""Ablation study: batched one-hidden-layer MLPs in numpy (independent networks trained side by side).

Every network has its own target row, L2 weight decay, learning rate, seed and mixup alpha; networks that share a
seed share the initial weights (for equal h and q) and the minibatch order (common random numbers across arms).
Loss per minibatch: 0.5 * sum_b w_b r_b^2 / sum_b w_b + 0.5 * wd * (||W1||^2 + ||W2||^2); Adam (0.9, 0.999, 1e-8).
"""
import numpy as np

SEED0 = 20261104


def _glorot(rng, fan_in, fan_out, dtype):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(dtype)


def train_batch(X, Y, nets, X_eval, epochs, ckpt_every, batch=32, W=None, dtype=np.float32, tag=0):
    """Train len(nets) independent MLPs on shared inputs.

    X: (n, q) training inputs; Y: (T, n) training targets (already standardised); W: (T, n) sample weights or None.
    nets: list of dicts with keys target (row of Y/W), h, wd, lr, seed, alpha (0 = no mixup).
          All nets in one call must share h.
    X_eval: list of (m_j, q) arrays evaluated at every checkpoint.
    Returns list over X_eval of arrays (n_ckpt, N, m_j) of standardised predictions, and the checkpoint epochs.
    """
    X = np.asarray(X, dtype)
    n, q = X.shape
    N = len(nets)
    h = nets[0]['h']
    assert all(c['h'] == h for c in nets)
    tgt = np.array([c['target'] for c in nets])
    Yn = np.asarray(Y, dtype)[tgt]                       # (N, n)
    Wn = None if W is None else np.asarray(W, dtype)[tgt]
    wd = np.array([c['wd'] for c in nets], dtype)[:, None, None]
    lr = np.array([c['lr'] for c in nets], dtype)[:, None, None]
    alpha = np.array([c['alpha'] for c in nets], float)
    seeds = np.array([c['seed'] for c in nets])
    useed = np.unique(seeds)
    sid = np.searchsorted(useed, seeds)
    # initial weights: depend only on (seed, q, h)
    W1 = np.empty((N, q, h), dtype); b1 = np.zeros((N, 1, h), dtype)
    W2 = np.empty((N, h, 1), dtype); b2 = np.zeros((N, 1, 1), dtype)
    init = {}
    for s in useed:
        rng = np.random.default_rng([SEED0, int(s), q, h])
        init[s] = (_glorot(rng, q, h, dtype), _glorot(rng, h, 1, dtype))
    for i, s in enumerate(seeds):
        W1[i], W2[i] = init[s]
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1a, b2a, eps = 0.9, 0.999, 1e-8
    t = 0
    rows = np.arange(N)[:, None]
    mix_nets = np.flatnonzero(alpha > 0)
    ua = sorted(set((int(seeds[i]), float(alpha[i])) for i in mix_nets))
    ckpts = list(range(ckpt_every, epochs + 1, ckpt_every))
    out = [np.empty((len(ckpts), N, len(Xe)), dtype) for Xe in X_eval]
    Xe_c = [np.asarray(Xe, dtype) for Xe in X_eval]
    ci = 0
    for ep in range(1, epochs + 1):
        perms = np.stack([np.random.default_rng([SEED0, 1, int(s), ep, n, tag]).permutation(n) for s in useed])
        order = perms[sid]                                # (N, n)
        if len(mix_nets):
            lam_all = np.ones((N, n), float)
            partner = np.empty((len(useed), n), int)
            for j, s in enumerate(useed):
                rp = np.random.default_rng([SEED0, 2, int(s), ep, n, tag])
                pp = np.arange(n)
                for st in range(0, n, batch):
                    blk = pp[st:st + batch]
                    pp[st:st + batch] = blk[rp.permutation(len(blk))]
                partner[j] = pp
            for (s, a) in ua:
                rl = np.random.default_rng([SEED0, 3, s, ep, n, tag, int(round(a * 1000))])
                lam = rl.beta(a, a, size=n)
                sel = np.flatnonzero((seeds == s) & (alpha == a))
                lam_all[sel] = lam[None, :]
            lam_all = lam_all.astype(dtype)
            part_pos = partner[sid]                       # positions within the epoch order
        for st in range(0, n, batch):
            bi = order[:, st:st + batch]                  # (N, b)
            Xb = X[bi]                                    # (N, b, q)
            yb = Yn[rows, bi]                             # (N, b)
            wb = None if Wn is None else Wn[rows, bi]
            if len(mix_nets):
                pj = np.take_along_axis(order, part_pos[:, st:st + batch], axis=1)
                lm = lam_all[:, st:st + batch]
                Xb = lm[:, :, None] * Xb + (1 - lm[:, :, None]) * X[pj]
                yb = lm * yb + (1 - lm) * Yn[rows, pj]
                if wb is not None:
                    wb = lm * wb + (1 - lm) * Wn[rows, pj]
            Z = np.matmul(Xb, W1) + b1                    # (N, b, h)
            H = np.maximum(Z, 0)
            o = np.matmul(H, W2)[:, :, 0] + b2[:, :, 0]   # (N, b)
            r = o - yb
            if wb is None:
                g = r / r.shape[1]
            else:
                g = wb * r / np.maximum(wb.sum(1, keepdims=True), 1e-12)
            gW2 = np.matmul(H.transpose(0, 2, 1), g[:, :, None]) + wd * W2
            gb2 = g.sum(1)[:, None, None]
            gH = g[:, :, None] * W2.transpose(0, 2, 1)    # (N, b, h)
            gZ = gH * (Z > 0)
            gW1 = np.matmul(Xb.transpose(0, 2, 1), gZ) + wd * W1
            gb1 = gZ.sum(1, keepdims=True)
            t += 1
            c1, c2 = 1 - b1a ** t, 1 - b2a ** t
            for p, gp, mp, vp in zip(params, (gW1, gb1, gW2, gb2), m, v):
                mp *= b1a; mp += (1 - b1a) * gp
                vp *= b2a; vp += (1 - b2a) * gp * gp
                p -= lr * (mp / c1) / (np.sqrt(vp / c2) + eps)
        if ci < len(ckpts) and ep == ckpts[ci]:
            for k, Xe in enumerate(Xe_c):
                He = np.maximum(np.matmul(Xe[None], W1) + b1, 0)
                out[k][ci] = np.matmul(He, W2)[:, :, 0] + b2[:, :, 0]
            ci += 1
    return out, np.array(ckpts)


def train_fast(X, Y, nets, X_eval, epochs, ckpt_every, batch=32, W=None, dtype=np.float32, tag=0):
    """Same model, data order and random numbers as train_batch, computed group-wise with 2-D BLAS calls.

    Networks are grouped by (seed, alpha): a group shares its (mixed) minibatch inputs, so its first layer is a single
    (b x q) @ (q x Ng*h) product. Returns the same structure as train_batch.
    """
    X = np.asarray(X, dtype)
    n, q = X.shape
    N = len(nets)
    h = nets[0]['h']
    assert all(c['h'] == h for c in nets)
    seeds = np.array([c['seed'] for c in nets])
    alpha = np.array([c['alpha'] for c in nets], float)
    useed = np.unique(seeds)
    Yf = np.asarray(Y, dtype)
    Wf = None if W is None else np.asarray(W, dtype)
    keys = sorted(set(zip(seeds.tolist(), alpha.tolist())))
    groups = []
    for (s, a) in keys:
        idx = np.flatnonzero((seeds == s) & (alpha == a))
        Ng = len(idx)
        rng = np.random.default_rng([SEED0, int(s), q, h])
        W1s, W2s = _glorot(rng, q, h, dtype), _glorot(rng, h, 1, dtype)
        tg = np.array([nets[i]['target'] for i in idx])
        g = dict(idx=idx, s=int(s), a=float(a), Ng=Ng, tg=tg,
                 W1=np.tile(W1s, (1, Ng)), b1=np.zeros((1, Ng * h), dtype),
                 W2=np.tile(W2s[:, 0][None, :], (Ng, 1)), b2=np.zeros(Ng, dtype),
                 wd1=np.repeat(np.array([nets[i]['wd'] for i in idx], dtype), h)[None, :],
                 wd2=np.array([nets[i]['wd'] for i in idx], dtype)[:, None],
                 lr1=np.repeat(np.array([nets[i]['lr'] for i in idx], dtype), h)[None, :],
                 lr2=np.array([nets[i]['lr'] for i in idx], dtype))
        g['tmp'] = np.empty_like(g['W1'])
        g['m'] = [np.zeros_like(g[k]) for k in ('W1', 'b1', 'W2', 'b2')]
        g['v'] = [np.zeros_like(g[k]) for k in ('W1', 'b1', 'W2', 'b2')]
        groups.append(g)
    b1a, b2a, eps = 0.9, 0.999, 1e-8
    t = 0
    ckpts = list(range(ckpt_every, epochs + 1, ckpt_every))
    out = [np.empty((len(ckpts), N, len(Xe)), dtype) for Xe in X_eval]
    Xe_c = [np.asarray(Xe, dtype) for Xe in X_eval]
    ci = 0
    for ep in range(1, epochs + 1):
        order = {int(s): np.random.default_rng([SEED0, 1, int(s), ep, n, tag]).permutation(n) for s in useed}
        partner, lam = {}, {}
        if np.any(alpha > 0):
            for s in useed:
                rp = np.random.default_rng([SEED0, 2, int(s), ep, n, tag])
                pp = np.arange(n)
                for st in range(0, n, batch):
                    blk = pp[st:st + batch]
                    pp[st:st + batch] = blk[rp.permutation(len(blk))]
                partner[int(s)] = order[int(s)][pp]
            for (s, a) in keys:
                if a > 0:
                    rl = np.random.default_rng([SEED0, 3, s, ep, n, tag, int(round(a * 1000))])
                    lam[(s, a)] = rl.beta(a, a, size=n).astype(dtype)
        t += 0
        for st in range(0, n, batch):
            t += 1
            c1, c2 = 1 - b1a ** t, 1 - b2a ** t
            for g in groups:
                s, a = g['s'], g['a']
                bi = order[s][st:st + batch]
                Xb = X[bi]
                yb = Yf[g['tg']][:, bi].T                 # (b, Ng)
                wb = None if Wf is None else Wf[g['tg']][:, bi].T
                if a > 0:
                    pj = partner[s][st:st + batch]
                    lm = lam[(s, a)][st:st + batch][:, None]
                    Xb = lm * Xb + (1 - lm) * X[pj]
                    yb = lm * yb + (1 - lm) * Yf[g['tg']][:, pj].T
                    if wb is not None:
                        wb = lm * wb + (1 - lm) * Wf[g['tg']][:, pj].T
                bsz = len(bi)
                Z = Xb @ g['W1'] + g['b1']                 # (b, Ng*h)
                H = np.maximum(Z, 0)
                H3 = H.reshape(bsz, g['Ng'], h)
                o = np.einsum('bnh,nh->bn', H3, g['W2']) + g['b2']
                r = o - yb
                if wb is None:
                    gr = r / bsz
                else:
                    gr = wb * r / np.maximum(wb.sum(0, keepdims=True), 1e-12)
                gW2 = np.einsum('bnh,bn->nh', H3, gr) + g['wd2'] * g['W2']
                gb2 = gr.sum(0)
                gZ = (gr[:, :, None] * g['W2'][None]).reshape(bsz, -1)
                gZ *= (Z > 0)
                gW1 = Xb.T @ gZ
                tmp = g['tmp']
                np.multiply(g['W1'], g['wd1'], out=tmp)
                gW1 += tmp
                gb1 = gZ.sum(0, keepdims=True)
                sc1, sc2 = 1.0 / c1, 1.0 / np.sqrt(c2)
                for k, gp, mp, vp, lrk in zip(('W1', 'b1', 'W2', 'b2'), (gW1, gb1, gW2, gb2), g['m'], g['v'],
                                              (g['lr1'], g['lr1'], g['lr2'][:, None], g['lr2'])):
                    if k == 'W1':
                        mp *= b1a; np.multiply(gp, 1 - b1a, out=tmp); mp += tmp
                        vp *= b2a; np.multiply(gp, gp, out=tmp); tmp *= (1 - b2a); vp += tmp
                        np.sqrt(vp, out=tmp); tmp *= sc2; tmp += eps
                        np.divide(mp, tmp, out=tmp); tmp *= lrk; tmp *= sc1
                        g[k] -= tmp
                    else:
                        mp *= b1a; mp += (1 - b1a) * gp
                        vp *= b2a; vp += (1 - b2a) * gp * gp
                        g[k] -= lrk * (mp * sc1) / (np.sqrt(vp) * sc2 + eps)
        if ci < len(ckpts) and ep == ckpts[ci]:
            for k, Xe in enumerate(Xe_c):
                for g in groups:
                    He = np.maximum(Xe @ g['W1'] + g['b1'], 0).reshape(len(Xe), g['Ng'], h)
                    out[k][ci][g['idx']] = (np.einsum('mnh,nh->mn', He, g['W2']) + g['b2']).T
            ci += 1
    return out, np.array(ckpts)


def loss_and_grad_single(X, y, w, W1, b1, W2, b2, wd):
    """Reference implementation for one network and one full batch (for gradient checks)."""
    Z = X @ W1 + b1
    H = np.maximum(Z, 0)
    o = (H @ W2)[:, 0] + b2[0, 0]
    r = o - y
    L = 0.5 * np.sum(w * r * r) / np.sum(w) + 0.5 * wd * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
    g = w * r / np.sum(w)
    gW2 = H.T @ g[:, None] + wd * W2
    gb2 = np.array([[g.sum()]])
    gZ = (g[:, None] * W2.T) * (Z > 0)
    gW1 = X.T @ gZ + wd * W1
    gb1 = gZ.sum(0, keepdims=True)
    return L, (gW1, gb1, gW2, gb2)
