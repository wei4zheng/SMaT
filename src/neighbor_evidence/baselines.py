"""Paper-based reimplementations, with local choices documented below.
XGB-Graph uses union means, 1/2 hops, two learning rates and three runs.
PREF-style uses a local empirical-Bayes shrinkage rule (fallback 12), histogram
boosting and extra trees, with a five-point mixture selected by AP and macro F1.
DPF-GFD uses cosine kNN (10/30), orders 2/3, a 64-unit MLP and three tree fits.
GraphSAGE uses a union graph. BWGNN sums order-two relation filters. Both use
64 hidden units, two learning rates and three initializations on ordinary graphs.
M combines GraphSAGE with both A logits in the report step.
Protocol B adds five outer folds and an internal validation split.
"""
import sys
from pathlib import Path
from math import factorial
import scipy.sparse as sp
import numpy as np
from .data import ROOT, mask, load
from .features import standard, context
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold, train_test_split
import lightgbm as lgb
from .models import logit


def xgbgraph(D, seed, jobs):
    import xgboost as xgb
    y, rows, va, ev = D["y"], D["vis"], D["va"], np.r_[D["va"], D["te"]]
    if len(D["R"]) == 1:
        a = D["R"][0].tocsr().astype(np.float32)
    else:
        a = (sum(D["R"]) > 0).astype(np.float32).tocsr()
    g = np.maximum(np.asarray(a.sum(1)).ravel(), 1e-12)
    H, best = [np.nan_to_num(D["x"]).astype(np.float32)], (-1.0, None, None)
    for _ in range(2):
        H.append(((a @ H[-1]) / g[:, None]).astype(np.float32))
        F = np.hstack(H)
        for lr in (0.05, 0.1):
            z = []
            for p in range(3):
                m = xgb.XGBClassifier(n_estimators=2000, learning_rate=lr, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                      eval_metric="aucpr", early_stopping_rounds=100, random_state=seed + 1000 * p, n_jobs=jobs)
                m.fit(F[rows], y[rows], eval_set=[(F[va], y[va])], verbose=False)
                z.append(logit(m.predict_proba(F[ev])[:, 1]))
            z = np.mean(z, axis=0)
            s = float(AP(y[va], z[:len(va)]))
            if s > best[0]:
                best = (s, z, f"L{len(H) - 1} lr{lr}")
    return best


def official_compute(d,n,s,seed,part,jobs):
    if part=='t2':
        from .features import inputs
        from .models import view
        features=inputs(d,['p3','xEN'])
        return {mode+k:view(d,f,d['te'],seed,jobs,mode=='B')
                for mode in 'AB' for k,f in features.items()}
    out={'xgb':xgbgraph(d,seed,jobs)[1]}
    if (n,s)==('tsocial','full'):
        return out
    # Outer held-out rows precede test rows in each prediction vector.
    rows,y=d['rows'],d['y']
    oof=np.full(len(rows),np.nan)
    scores=[]
    folds=StratifiedKFold(5,shuffle=True,random_state=seed+4242)
    for i,(t,g) in enumerate(folds.split(rows,y[rows])):
        tr,v=train_test_split(rows[t],test_size=.2,stratify=y[rows[t]],random_state=seed+9+i)
        assert (y[tr]>=0).all() and (y[v]>=0).all()
        fold=dict(d,vis=tr,va=v,te=np.r_[rows[g],d['te']])
        z=xgbgraph(fold,seed,jobs)[1][len(v):]
        oof[g]=z[:len(g)]
        scores.append(z[len(g):])
    out['Bxgb']=np.r_[oof,np.mean(scores,axis=0)]
    return out

# Additional paper baselines


def bag(D, F, seed, jobs, reps):
    y, rows, va = D["y"], D["vis"], D["va"]
    ev = np.concatenate([va, D["te"]])
    z = []
    for p in range(reps):
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, metric="average_precision",
                               min_child_samples=20, random_state=seed + 1000 * p, n_jobs=jobs, verbose=-1)
        m.fit(F[rows], y[rows], eval_set=[(F[va], y[va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
        z.append(logit(m.predict_proba(F[ev])[:, 1]))
    return np.mean(z, axis=0)


def normalised(a):
    g = np.asarray(a.sum(1)).ravel()
    s = sp.diags(np.where(g > 0, 1 / np.sqrt(np.maximum(g, 1e-12)), 0).astype(np.float32))
    return (s @ a @ s).tocsr().astype(np.float32)


def union(D):
    a = sum(r for r in D["R"])
    a = ((a + a.T) > 0).astype(np.float32).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return normalised(a)


def knn(x, k, block=2000):
    """Cosine k-nearest neighbours by brute force, similarity weights, symmetrised."""
    import torch
    u = torch.from_numpy(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9))
    n, J, V = len(x), [], []
    for i in range(0, n, block):
        s = u[i:i + block] @ u.T
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        v, j = s.topk(k, dim=1)
        J.append(j.numpy())
        V.append(v.clamp(min=0).numpy())
    a = sp.csr_matrix((np.vstack(V).ravel(), np.vstack(J).ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
    return a.maximum(a.T).tocsr()


def kernel(S, x, p, q):
    """(L/2)^p (I - L/2)^q x / (2B) with L = I - S, so L/2 = (I - S)/2 and I - L/2 = (I + S)/2."""
    for _ in range(q):
        x = (x + S @ x) / 2
    for _ in range(p):
        x = (x - S @ x) / 2
    return x * (factorial(p + q + 1) / (factorial(p) * factorial(q)) / 2)


def embed(F, D, seed, hidden=64, epochs=200):
    """Two-layer MLP on standardised filter outputs; hidden representation of the best validation epoch."""
    import torch
    torch.manual_seed(seed)
    y, rows, va = D["y"], D["vis"], D["va"]
    X = torch.from_numpy(standard(F))
    yl = torch.from_numpy((y[rows] == 1).astype(np.int64))
    w = torch.tensor([1.0, float((yl == 0).sum() / max(int((yl == 1).sum()), 1))])
    body = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
    head = torch.nn.Linear(hidden, 2)
    opt = torch.optim.Adam([*body.parameters(), *head.parameters()], lr=0.01)
    best, keep = -1.0, None
    Xl, Xv = X[rows], X[va]
    for _ in range(epochs):
        body.train()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(head(body(Xl)), yl, weight=w).backward()
        opt.step()
        body.eval()
        with torch.no_grad():
            s = float(AP(y[va], torch.softmax(head(body(Xv)), 1)[:, 1].numpy()))
        if s > best:
            best, keep = s, {k: v.clone() for k, v in body.state_dict().items()}
    body.load_state_dict(keep)
    with torch.no_grad():
        return torch.cat([body(X[i:i + 50_000]) for i in range(0, len(X), 50_000)]).numpy(), best


def evidence(D,a):
    t=D['vis']
    known=np.zeros(a.shape[0])
    known[t]=1
    fraud=np.zeros_like(known)
    fraud[t]=D['y'][t]
    m,k=a@known,a@fraud
    pi=(fraud.sum()-fraud)/(len(t)-known)
    q=np.divide(k,m,out=pi.copy(),where=m>0)
    i=t[m[t]>0]
    kap=12.
    if len(i)>=2:
        h=m[i].sum()
        p=k[i].sum()/h
        v=p*(1-p)
        tau=max((m[i]@(q[i]-p)**2-v*len(i))/h,1e-12)
        kap=np.clip(v/tau-1,2,100)
    mu=(k+kap*pi)/(m+kap)
    var=mu*(1-mu)/(m+kap+1)
    return np.column_stack((q,mu,var,np.log1p(m),m>0,q-mu,pi))


def pref(D,s,j):
    from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
    from threadpoolctl import threadpool_limits
    a,h=context(D)
    x=np.hstack([D['x'],h])
    del h
    t,v=D['vis'],D['va']
    ev=np.r_[v,D['te']]
    y=D['y']
    with threadpool_limits(limits=j):
        c=HistGradientBoostingClassifier(max_iter=180,learning_rate=.05,max_leaf_nodes=31,
            l2_regularization=1.,class_weight='balanced',early_stopping=False,random_state=s+303
            ).fit(x[t],y[t]).predict_proba(x[ev])[:,1]
    x=np.hstack([x,evidence(D,a)])
    e=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=10,class_weight='balanced',
        random_state=s+404,n_jobs=j).fit(x[t],y[t]).predict_proba(x[ev])[:,1]
    def key(w):
        p=w*c[:len(v)]+(1-w)*e[:len(v)]
        ap=AP(y[v],p)
        order=np.argsort(p)
        b=np.searchsorted(p[order],np.arange(1,100)/100)
        fn=np.r_[0,y[v][order].cumsum()][b]
        tp=y[v].sum()-fn
        tn=b-fn
        fp=len(v)-b-tp
        f=np.max(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))
        name={0:'E',1:'C'}.get(w,f'CE{w}')
        return ((f+ap)/2,ap,f,name)
    w=max([1,0,.25,.5,.75],key=key)
    p=np.clip(w*c+(1-w)*e,1e-6,1-1e-6)
    return np.log(p/(1-p))


def pref_worker(file,s,j):
    try:
        np.save(file,pref(mask(load('tsocial',s,1.),1.,s),s,j))
    except MemoryError:
        sys.exit(9)


def limited_pref(s,j):
    import multiprocessing as mp, tempfile
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        file=Path(temp)/'z.npy'
        child=mp.Process(target=pref_worker,args=(file,s,j))
        child.start()
        child.join(7200)
        if child.is_alive():
            child.terminate()
            child.join()
            return dict(skip='skipped: over two hours')
        if child.exitcode==9:
            return dict(skip='skipped: out of memory')
        if child.exitcode:
            raise RuntimeError(child.exitcode)
        return dict(pref=np.load(file))


def rivals(D,n,r,s,j):
    import torch
    torch.set_num_threads(j)
    out=dict(lgb=bag(D,np.nan_to_num(D['x']).astype('f'),s,j,3),xgb=xgbgraph(D,s,j)[1])
    rows,y=D['rows'],D['y']
    if not (n=='tsocial' and r==1):  # XGB-Graph-B skipped on full-label T-Social (cost)
        oof=np.full(len(rows),np.nan)
        scores=[]
        for i,(t,g) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s+4242).split(rows,y[rows])):
            tr,v=train_test_split(rows[t],test_size=.2,stratify=y[rows[t]],random_state=s+9+i)
            assert (y[tr]>=0).all() and (y[v]>=0).all()
            fold=dict(D,vis=tr,va=v,te=np.r_[rows[g],D['te']])
            z=xgbgraph(fold,s,j)[1][len(v):]
            oof[g]=z[:len(g)]
            scores.append(z[len(g):])
        out['Bxgb']=np.r_[oof,np.mean(scores,axis=0)]
    if n!='tsocial':
        x,S=standard(D['x']),union(D)
        N=[normalised(knn(x,k)) for k in (10,30)]
        best=-1
        for C in (2,3):
            B=np.hstack([kernel(S,x,p,C-p) for p in range(C+1)])
            for q in N:
                F=np.hstack([B,kernel(q,x,0,C)])
                z=bag(D,embed(F,D,s)[0],s,j,3)
                ap=AP(y[D['va']],z[:len(D['va'])])
                if ap>best:
                    best,out['dpf']=ap,z
        del F,B,N
    out.update(limited_pref(s,j) if n=='tsocial' and r==1 else dict(pref=pref(D,s,j)))
    return out


def nets(D,n,s,old):
    import torch
    from . import networks as net
    if n=='tsocial':
        return dict(sage=net.sage(D,s,train_chunks=8)[0])
    v=D['va']
    out={}
    for k,(make,score,batch) in net.jobs(D,['sage'] if old else ['sage','bwgnn']).items():
        best=-1
        for lr in (.001,.01):
            z=np.mean([logit(net.train(make,score,D,s+100*i,lr,batch)[1]) for i in range(3)],axis=0)
            ap=AP(D['y'][v],z[:len(v)])
            if ap>best:
                best,out[k]=ap,z
        torch.cuda.empty_cache()
    return out
