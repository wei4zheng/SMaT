import itertools
import numpy as np
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold, train_test_split
import lightgbm as lgb
from .features import statistics, context
from .evidence import K, P, folds, known, risk_evidence, matched

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def grid(m):
    return np.array([w for w in itertools.product(range(11), repeat=m) if sum(w) == 10]) / 10


def fuse(y, Z, nv):
    """Weights by validation AUPRC; returns validation and test AUPRC and the weights."""
    W = grid(len(Z))
    s = [AP(y[:nv], sum(w * z[:nv] for w, z in zip(q, Z))) for q in W]
    w = W[int(np.argmax(s))]
    return float(max(s)), float(AP(y[nv:], sum(q * z[nv:] for q, z in zip(w, Z)))), w.tolist()


def view(D, F, ev, seed, jobs, cross):
    y, vv = D["y"], D["va"]
    rows = D["rows"] if cross else D["vis"]
    b = np.hstack([D["x"], F]).astype(np.float32, copy=False)
    allowed = np.zeros(len(y), bool)
    allowed[D["rows"]] = True
    assert allowed[rows].all() and np.all(y[~allowed] == -1)

    def features(i, e):
        return b[i] if e is None else np.hstack([b[i], e[i]]).astype(np.float32, copy=False)

    def fit(train, valid, state, e=None):
        assert allowed[train].all() and allowed[valid].all()
        assert not np.intersect1d(train, valid).size
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, metric="average_precision",
            min_child_samples=20, random_state=state, n_jobs=jobs, verbose=-1)
        m.fit(features(train, e), y[train], eval_set=[(features(valid, e), y[valid])],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
        return lambda x: logit(m.predict_proba(x)[:, 1])

    results = []
    for p in range(P):
        s = seed + 1000*p
        M, E = matched(D, rows, vv, s, b, fit, cross)

        def predict(model, idx):
            return np.mean([model(features(idx, e)) for e in E], axis=0)

        if not cross:
            results.append(predict(fit(rows, vv, s, M), np.r_[vv, ev]))
        else:
            split = StratifiedKFold(5, shuffle=True, random_state=s+4242)
            oof = np.full(len(rows), np.nan)
            scores = []
            for t, g in split.split(rows, y[rows]):
                model = fit(rows[t], rows[g], s, M)
                oof[g] = model(features(rows[g], M))
                scores.append(predict(model, ev))
            assert np.isfinite(oof).all()
            results.append(np.r_[oof, np.mean(scores, axis=0)])
        del M, E
    return np.mean(results, axis=0)


def simple(D,F,s,j,ordinary):
    b=np.hstack([D['x'],F]).astype('f')
    rows,y,te=D['rows'],D['y'],D['te']
    def fit(x,t,v,state):
        assert np.all(y[t]>=0) and np.all(y[v]>=0) and not np.intersect1d(t,v).size
        m=lgb.LGBMClassifier(n_estimators=2000,learning_rate=.05,num_leaves=31,
            subsample=.8,colsample_bytree=.8,metric='average_precision',min_child_samples=20,
            random_state=state,n_jobs=j,verbose=-1)
        m.fit(x[t],y[t],eval_set=[(x[v],y[v])],eval_metric='average_precision',
              callbacks=[lgb.early_stopping(100,verbose=False)])
        return lambda q: logit(m.predict_proba(q)[:,1])
    result=[]
    for p in range(P):
        state=s+1000*p
        x=b
        if ordinary:
            f=folds(D,rows,state)
            scores=[]
            for k in range(K):
                kept=rows[f[rows]!=k]
                seed=state+17*(k+1)
                t,v=train_test_split(kept,test_size=.2,stratify=y[kept],random_state=seed+9)
                scores.append(fit(b,t,v,seed)(b).astype('f'))
            z=np.mean(scores,axis=0)
            z[rows]=np.stack(scores)[f[rows],rows]
            x=np.hstack([b,risk_evidence(D,z,known(D,rows))]).astype('f')
        oof=np.full(len(rows),np.nan)
        test=[]
        for t,g in StratifiedKFold(5,shuffle=True,random_state=state+4242).split(rows,y[rows]):
            model=fit(x,rows[t],rows[g],state)
            oof[g]=model(x[rows[g]])
            test.append(model(x[te]))
        result.append(np.r_[oof,np.mean(test,axis=0)])
    return np.mean(result,axis=0)


def ablate(D,F,n,r,s,j):
    def tree(f):
        return view(D,f,D['te'],s,j,True)
    p,x=F['p3'],F['xEN']
    d=D['x'].shape[1]
    h=len(D['R'])
    block=np.arange(x.shape[1])//d
    assert x.shape[1]==3*h*d
    out={}
    if n=='yelpchi':
        remove=np.isin(block,[0,h,h+1]) & np.isin(np.arange(x.shape[1])%d,[27,28,31])
        assert remove.sum()==9
        out['a11']=tree(x[:,~remove])
    if r<1:
        for k,f in F.items():
            out['a3'+k]=simple(D,f,s,j,False)
            out['a4'+k]=simple(D,f,s,j,True)
        out['a5']=tree(np.hstack([p,x]))
        out['a6']=tree(x[:,block>=h])
        out['a7']=tree(x[:,(block<h)|((block-h)%2==1)])
        out['a8']=tree(x[:,(block<h)|((block-h)%2==0)])
        out['a9']=tree(statistics(D)[1])
        out['a10']=tree(context(D)[1])
    return out
