import numpy as np
import scipy.sparse as sp
import os
from pathlib import Path
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

DATA = Path(os.environ.get("GRAPH_DATA", "data"))
REVIEWS = Path(os.environ.get("REVIEW_DATA", DATA))
ROOT = Path(os.environ.get("GRAPH_OUTPUT", "outputs"))
MASKS = ROOT / "gadbench_masks"
KEYS = ("tr", "va", "te")
NAMES = ("amazon", "yelp", "tfinance", "tolokers", "questions", "tsocial", "elliptic", "reddit", "weibo")
BINARY_ONLY = ("reddit", "weibo")  # used only with the ten full GADBench splits (Table 7)
LOW = [(n, .1) for n in ("yelpchi","amazon","elliptic","tfinance","tolokers","questions")]
LOW += [(n, .01) for n in ("yelpchi","elliptic","tfinance")] + [("tsocial", .001)]
ALL = [(n, 1.) for n in dict(LOW)] + LOW


def reviews(name, seed):
    amazon = name == "amazon"
    mat = loadmat(REVIEWS / name / ("Amazon.mat" if amazon else "YelpChi.mat"))
    x = mat["features"]
    if sp.issparse(x):
        x = x.toarray()
    y = mat["label"].reshape(-1).astype(np.int64)
    ids = np.arange(3305 if amazon else 0, len(y), dtype=np.int64)
    tr, rest = train_test_split(ids, train_size=.6, stratify=y[ids], random_state=seed)
    va, te = train_test_split(rest, train_size=.5, stratify=y[rest], random_state=seed)
    keys = ("upu","usu","uvu") if amazon else ("rur","rsr","rtr")
    R = []
    for key in keys:
        a = sp.csr_matrix(mat["net_"+key].tocsr().astype(np.float32), dtype=np.float64)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data[:] = 1.
        R.append(a.tocsr())
    return dict(x=np.asarray(x,np.float32), y=y, tr=np.sort(tr), va=np.sort(va), te=np.sort(te),
                vis=np.sort(tr), R=R, deg=[np.asarray(a.sum(1)).ravel() for a in R])


def payment(name, seed, rate):
    rng = np.random.default_rng(seed)
    if name == "tfinance":
        z = np.load(DATA / "tfinance" / "tfinance.npz")
        n = len(z["y"])
        a = sp.csr_matrix((np.ones(len(z["indices"])), z["indices"], z["indptr"]), shape=(n, n))
        x, y, t, R = np.log1p(z["x"]), z["y"], None, [a]
        part = np.empty(n, np.int8)
        for c in (0, 1):
            q = rng.permutation(np.flatnonzero(y == c))
            i, j = round(0.6 * len(q)), round(0.8 * len(q))
            part[q[:i]], part[q[i:j]], part[q[j:]] = 0, 1, 2
        tr, va, te = (np.flatnonzero(part == p) for p in range(3))
        scale = tr
    else:
        z = np.load(DATA / "elliptic" / "elliptic.npz")
        y, t, n = z["y"], z["t"], len(z["y"])
        x = np.hstack([z["X"][:, 1:22], z["X"][:, 94:130]])  # f2-f22, f95-f130
        e = np.ones(len(z["src"]))
        R = [sp.csr_matrix((e, (z["dst"], z["src"])), shape=(n, n)), sp.csr_matrix((e, (z["src"], z["dst"])), shape=(n, n))]
        for a in R:
            a.setdiag(0)
            a.eliminate_zeros()
            a.data[:] = 1.0
        tr, va, te = (np.flatnonzero((t >= lo) & (t <= hi) & (y >= 0)) for lo, hi in ((1, 29), (30, 34), (35, 49)))
        scale = np.flatnonzero(t <= 29)
    vis = tr if rate >= 1 else np.sort(np.concatenate([rng.permutation(tr[y[tr] == c])[:max(1, round(rate * (y[tr] == c).sum()))] for c in (0, 1)]))
    return dict(x=x.astype(np.float32), y=y.astype(np.int64), tr=tr, va=va, te=te, vis=vis, R=R, t=t, scale=scale,
                deg=[np.asarray(a.sum(1)).ravel() for a in R])


def social(name, seed, rate):
    z = np.load(DATA / "tsocial" / "tsocial.npz")
    y = z["y"].astype(np.int64)
    n, rng, part = len(y), np.random.default_rng(seed), np.empty(len(y), np.int8)
    a = sp.csr_matrix((np.ones(len(z["indices"]), np.float32), z["indices"], z["indptr"]), shape=(n, n))
    for c in (0, 1):
        q = rng.permutation(np.flatnonzero(y == c))
        i, j = round(0.6 * len(q)), round(0.8 * len(q))
        part[q[:i]], part[q[i:j]], part[q[j:]] = 0, 1, 2
    tr, va, te = (np.flatnonzero(part == p) for p in range(3))
    vis = np.sort(np.concatenate([rng.permutation(tr[y[tr] == c])[:max(1, round(rate * (y[tr] == c).sum()))] for c in (0, 1)]))
    return dict(x=np.log1p(z["x"]).astype(np.float32), y=y, tr=tr, va=va, te=te, vis=vis, R=[a], t=None, scale=tr,
                deg=[np.diff(a.indptr).astype(np.float64)])


def load(name, seed, rate):
    if name == "tsocial":
        return social(name, seed, rate)
    if name not in ("tolokers", "questions"):
        return payment(name, seed, rate) if name in ("elliptic", "tfinance") else reviews(name, seed)
    import scipy.sparse as sp
    z = np.load(DATA / name / f"{name}.npz", allow_pickle=False)
    y, e, n, rng = z["node_labels"].astype(np.int64), z["edges"], len(z["node_labels"]), np.random.default_rng(seed)
    a = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1.0
    part = np.empty(n, np.int8)
    for c in (0, 1):
        q = rng.permutation(np.flatnonzero(y == c))
        i, j = round(0.6 * len(q)), round(0.8 * len(q))
        part[q[:i]], part[q[i:j]], part[q[j:]] = 0, 1, 2
    tr, va, te = (np.flatnonzero(part == p) for p in range(3))
    vis = np.sort(np.concatenate([rng.permutation(tr[y[tr] == c])[:max(1, round(rate * (y[tr] == c).sum()))] for c in (0, 1)]))
    return dict(x=z["node_features"].astype(np.float32), y=y, tr=tr, va=va, te=te, vis=vis, R=[a], t=None, scale=tr, deg=[np.asarray(a.sum(1)).ravel()])


def sample(y,idx,seed,rate):
    out=[]
    for c in (0,1):
        q=np.random.default_rng(seed+c).permutation(idx[y[idx]==c])
        sizes=[max(1,round(a*len(q))) for a in (.001,.01,.1,1.)]
        assert sizes==sorted(sizes) and sizes[-1]==len(q)
        out.append(q[:max(1,round(rate*len(q)))])
    return np.sort(np.concatenate(out))


def mask(raw,r,s,old=False,fixed=None):
    y=raw['y']
    if fixed is None:
        vt=sample(y,raw['tr'],s+7001,r)
        vv=raw['va'] if old else sample(y,raw['va'],s+7555,r)
    else:
        vt,vv=fixed
    rows=np.union1d(vt,vv)
    assert np.isin(vt,raw['tr']).all() and np.isin(vv,raw['va']).all()
    assert len(rows)==len(vt)+len(vv) and not np.intersect1d(rows,raw['te']).size
    z=np.full(len(y),-1,np.int64)
    z[rows]=y[rows]
    assert np.array_equal(np.flatnonzero(z>=0),rows) and (z[vt]==1).sum()>=10
    D={k:raw[k] for k in ('x','R','deg','scale','t','tr','te') if k in raw}
    return dict(D,y=z,vis=vt,va=vv,rows=rows)


def split(z,s,i):
    col = i + (10 if s=='semi' else 0)
    return tuple(z[f'{k}_{col}'].astype(np.int64) for k in KEYS)


def masked(raw,n,s,ids):
    tr,va,te = ids
    rows = np.union1d(tr,va)
    assert len(rows)==len(tr)+len(va)
    y = np.full(len(raw['y']),-1,np.int64)
    y[rows] = raw['y'][rows]
    assert np.array_equal(np.flatnonzero(y>=0),rows) and np.all(y[te]==-1)
    if s=='semi':
        assert all(len(q)==100 and y[q].sum()==20 for q in (tr,va))
    d = {k:raw[k] for k in ('x','R','deg','t') if k in raw}
    if n=='elliptic':
        with np.load(DATA/n/'elliptic.npz',allow_pickle=False) as z:
            d['x']=z['X'].astype('f',copy=False)
        d['scale']=np.flatnonzero(d['t']<=25)
        assert d['x'].shape==(len(y),166) and len(d['R'])==2
        assert not known(d,rows).size
    elif n not in ('yelp','amazon'):
        d['scale']=tr
    return dict(d,y=y,tr=tr,vis=tr,va=va,te=te,rows=rows)

from .evidence import known


def official(name):
    if name in BINARY_ONLY:
        from .gadbench import graph
        return graph(DATA / 'gadbench' / 'raw' / 'datasets' / name)
    return load('yelpchi' if name == 'yelp' else name, 40, 1.0)
