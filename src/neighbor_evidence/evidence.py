"""Receiver-specific first-stage evidence. Only retained labels may enter messages."""
import numpy as np
from sklearn.model_selection import train_test_split

K = 5
P = 5
NONE = np.empty(0, np.int64)


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def folds(D, rows, seed):
    rng = np.random.default_rng(1000 + seed)
    fold = np.full(len(D["y"]), -1)
    for c in (0, 1):
        q = rng.permutation(rows[D["y"][rows] == c])
        fold[q] = np.arange(len(q)) % K
    return fold


def known(D, rows):
    return NONE if D.get("t") is not None else rows


def row_max(a, v):
    out = np.full(a.shape[0], np.nan)
    d = v[a.indices]
    ne = np.flatnonzero(np.diff(a.indptr) > 0)
    out[ne] = np.maximum.reduceat(d, a.indptr[ne])
    return out


def risk_evidence(D, z, rows):
    """z: logit scores of all nodes; rows: labels known to this pipeline."""
    z = np.clip(z, -8, 8)
    zc = z.copy()
    zc[rows] = np.where(D["y"][rows] == 1, 8.0, -8.0)
    p = sig(zc)
    b = []
    for a, d in zip(D["R"], D["deg"]):
        dd = np.maximum(d, 1)
        m = (a @ z) / dd
        s = np.sqrt(np.maximum((a @ z ** 2) / dd - m ** 2, 0))
        b += [np.where(d > 0, q, np.nan) for q in (m, s, row_max(a, z), (a @ p) / dd)]
    return np.column_stack(b).astype(np.float32)


def matched(D, rows, vv, s, b, fit, cross, assignment=None):
    y = D["y"]
    allowed = y >= 0
    f = folds(D, rows, s) if assignment is None else assignment
    E = []
    for k in range(K):
        kept = rows[f[rows] != k]
        state = s + 17*(k+1)
        train, valid = kept, vv
        if cross:
            train, valid = train_test_split(kept, test_size=0.2, stratify=y[kept],
                                            random_state=state+9)
        z = fit(train, valid, state)(b).astype(np.float32)
        visible = known(D, kept)
        assert allowed[visible].all() and np.isin(visible, kept).all()
        E.append(risk_evidence(D, z, visible))
    M = np.nanmean(np.stack(E), axis=0).astype(np.float32)
    for k, e in enumerate(E):
        M[f == k] = e[f == k]

    return M, E
