import numpy as np

def order_basis(x_train, x_eval):
    x_train = np.asarray(x_train, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)

def order_residual_labels(y, order):
    y = np.asarray(y, dtype=np.float64)
    order = np.asarray(order, dtype=np.float64)

    def fn(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        xtr = np.column_stack([np.ones(len(tr)), btr])
        xev = np.column_stack([np.ones(len(ev)), bev])
        m = np.isfinite(y[tr])
        coef, *_ = np.linalg.lstsq(xtr[m], y[tr][m], rcond=None)
        out_tr = np.full(len(y), np.nan)
        out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - xtr @ coef
        out_ev[ev] = y[ev] - xev @ coef
        return out_tr, out_ev
    return fn
