import numpy as np
import scipy.sparse as sp


def standard(x):
    x = np.nan_to_num(np.asarray(x, np.float64))
    return ((x - x.mean(0)) / np.maximum(x.std(0), 1e-9)).astype(np.float32)


def scaled(a, how):
    a = a.astype(np.float32).tocsr()
    inv = lambda g, e: sp.diags(np.where(g > 0, np.maximum(g, 1e-12) ** -e, 0).astype(np.float32))
    r, c = np.asarray(a.sum(1)).ravel(), np.asarray(a.sum(0)).ravel()
    return ((inv(r, 1.0) @ a) if how == "P" else (inv(r, 0.5) @ a @ inv(c, 0.5))).tocsr()


def powers(D, C):
    x, b = np.nan_to_num(D["x"].astype(np.float32)), []
    for a, g in zip(D["R"], D["deg"]):
        S, v = scaled(a, "P"), x
        b.append(np.log1p(g)[:, None])
        for _ in range(C):
            v = S @ v
            b.append(np.where(g[:, None] > 0, v, np.nan))
    return np.hstack(b).astype(np.float32)


def edge_blocks(D, tol=0.1, chunk=2_000_000):
    x = standard(D["x"])
    n, d = x.shape
    out = {k: [] for k in "AEN"}
    for a, g in zip(D["R"], D["deg"]):
        ptr, idx = a.indptr, a.indices
        A, E, N0, N1 = (np.full((n, d), np.nan, np.float32) for _ in range(4))
        i0 = 0
        while i0 < n:  # receivers in blocks of at most `chunk` links
            i1 = max(i0 + 1, int(np.searchsorted(ptr, ptr[i0] + chunk, side="right")) - 1)
            c = np.diff(ptr[i0:i1 + 1])
            ne = np.flatnonzero(c > 0)
            if len(ne):
                u = np.abs(x[idx[ptr[i0]:ptr[i1]]] - np.repeat(x[i0:i1], c, axis=0))
                s, r, m = (ptr[i0:i1] - ptr[i0])[ne], i0 + ne, c[ne][:, None]
                A[r] = np.add.reduceat(u, s, axis=0) / m
                E[r] = np.minimum.reduceat(u, s, axis=0)
                N0[r] = np.add.reduceat((u <= 1e-6).astype(np.float32), s, axis=0) / m
                N1[r] = np.add.reduceat((u <= tol).astype(np.float32), s, axis=0) / m
            i0 = i1
        out["A"].append(A)
        out["E"].append(E)
        out["N"] += [N0, N1]
    return {k: np.hstack(b) for k, b in out.items()}


def statistics(D, chunk=2_000_000):
    """Per relation: neighbour mean, min, max, sd of every standardised attribute (NaN without neighbours)."""
    x = standard(D["x"])
    n, d = x.shape
    S, G = [], []
    for a, g in zip(D["R"], D["deg"]):
        ptr, idx = a.indptr, a.indices
        M, L, U, V = (np.full((n, d), np.nan, np.float32) for _ in range(4))
        i0 = 0
        while i0 < n:
            i1 = max(i0 + 1, int(np.searchsorted(ptr, ptr[i0] + chunk, side="right")) - 1)
            c = np.diff(ptr[i0:i1 + 1])
            ne = np.flatnonzero(c > 0)
            if len(ne):
                u = x[idx[ptr[i0]:ptr[i1]]].astype(np.float64)
                s, r, m = (ptr[i0:i1] - ptr[i0])[ne], i0 + ne, c[ne][:, None]
                mu = np.add.reduceat(u, s, axis=0) / m
                M[r], L[r], U[r] = mu, np.minimum.reduceat(u, s, axis=0), np.maximum.reduceat(u, s, axis=0)
                V[r] = np.sqrt(np.maximum(np.add.reduceat(u * u, s, axis=0) / m - mu * mu, 0))
            i0 = i1
        S += [np.log1p(g)[:, None].astype(np.float32), M, L, U, V]
        G += [x - M, np.abs(x - M)]
    return np.hstack(S), np.hstack(G)


def context(D):
    a=sum(D['R']).tocsr()
    a=a.maximum(a.T).astype(np.float32)
    a.setdiag(0)
    a.eliminate_zeros()
    a.sum_duplicates()
    a.data.fill(1)
    g=np.diff(a.indptr)
    x=D['x']
    u=(a@x+x)/(g+1).astype(np.float32)[:,None]
    return a,np.column_stack((u,abs(x-u),np.log1p(g).astype('f'),g>0))


def inputs(D, views):
    F = {"p3": powers(D, 3)}
    E = edge_blocks(D)
    F["xEN"] = np.hstack([E["E"], E["N"]]).astype(np.float32)
    if "xAEN" in views:
        F["xAEN"] = np.hstack([E["A"], E["E"], E["N"]]).astype(np.float32)
    del E
    if {"xS", "xG"} & set(views):
        F["xS"], F["xG"] = statistics(D)
    return {v: F[v] for v in views}
