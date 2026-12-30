"""Convert local archives after extraction. No network access."""
import numpy as np
import scipy.sparse as sp
import argparse
from _package import module

data = module("data")

def finance(N):
    raw = np.memmap(N + "/tfinance/raw/tfinance", np.uint8, "r")
    arr = lambda pos, nd, dt, n: np.frombuffer(raw, dt, n, pos + 32 + 8 * nd + 8)
    u, v = arr(4594, 1, np.int64, 42445086), arr(339565330, 1, np.int64, 42445086)
    lab = arr(679126161, 2, np.int64, 39357 * 2).reshape(-1, 2); x = arr(679755944, 2, np.float64, 39357 * 10).reshape(-1, 10)
    n = len(lab)
    a = sp.csr_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n, n))
    a.setdiag(0); a.eliminate_zeros(); a.data[:] = 1; d = np.diff(a.indptr); y = lab[:, 1]
    np.savez(N + "/tfinance/tfinance.npz", indptr=a.indptr, indices=a.indices.astype(np.int32), x=x.astype(np.float32), y=y.astype(np.int64))


def bitcoin(N):
    import pandas as pd
    P = N + "/elliptic/raw/elliptic_bitcoin_dataset/elliptic_txs_"
    f = pd.read_csv(P + "features.csv", header=None); c = pd.read_csv(P + "classes.csv"); e = pd.read_csv(P + "edgelist.csv")
    assert (f[0].values == c.txId.values).all() and f.shape[1] == 167
    t = f[1].values.astype(np.int64); ix = pd.Series(np.arange(len(f)), index=f[0].values)
    s, r = ix[e.txId1].values, ix[e.txId2].values
    y = c["class"].map({"1": 1, "2": 0, "unknown": -1}).values.astype(np.int64)
    X = f.iloc[:, 1:].values.astype(np.float32)
    np.savez(N + "/elliptic/elliptic.npz", X=X, t=t, y=y, src=s, dst=r)


def social(N):
    raw = np.memmap(N + "/raw/tsocial", np.uint8, "r")
    arr = lambda pos, nd, dt, n: np.frombuffer(raw, dt, n, pos + 32 + 8 * nd + 8)
    n, m = 5781065, 146211016
    ptr, ind = arr(4594, 1, np.int64, n + 1), arr(46253170, 1, np.int64, m)
    x, y = arr(2385629570, 2, np.int64, 10 * n).reshape(n, 10), arr(2848114839, 1, np.int64, n)
    a = sp.csr_matrix((np.ones(m, np.float32), ind.astype(np.int32), ptr.copy()), shape=(n, n))
    a.sort_indices(); b = a.copy(); b.sum_duplicates()
    if b.diagonal().any():
        b.setdiag(0); b.eliminate_zeros()
    b.data[:] = 1; d = np.diff(b.indptr)
    np.savez(N + "/tsocial.npz", indptr=b.indptr.astype(np.int64), indices=b.indices.astype(np.int32), x=x.astype(np.float32), y=y.astype(np.int8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=["yelpchi" if n=="yelp" else n for n in data.NAMES])
    for name in parser.parse_args().names:
        if name == "tfinance":
            finance(str(data.DATA))
        elif name == "tsocial":
            social(str(data.DATA / name))
        elif name == "elliptic":
            bitcoin(str(data.DATA))
        else:
            graph = data.load(name,40,1.)
            print(name,graph["x"].shape,len(graph["R"]))
            del graph
