"""Synthetic checks use no files or held-out performance measures."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _package import module
import numpy as np
import scipy.sparse as sp
data, models = module("data"), module("models")
inputs = module("features").inputs
folds = module("evidence").folds


def graph():
    rng = np.random.default_rng(77)
    i = np.arange(400)
    a = sp.csr_matrix((np.ones(len(i)), (i, (i+1) % len(i))), shape=(400,400))
    a = a + a.T
    return dict(x=rng.normal(size=(400,4)).astype('f'), R=[a], deg=[np.full(400,2.)],
                y=i % 2, tr=i[:240], va=i[240:320], te=i[320:], scale=i[:240], t=None)


class Isolation(unittest.TestCase):
    def test_nested(self):
        raw = graph()
        for key, offset in [('tr',7001), ('va',7555)]:
            sets = [set(data.sample(raw['y'],raw[key],offset,r)) for r in (.001,.01,.1,1.)]
            self.assertTrue(all(x <= z for x,z in zip(sets,sets[1:])))
            self.assertEqual(sets[-1], set(raw[key]))

    def test_test_shuffle(self):
        raw = graph()
        other = dict(raw, y=raw['y'].copy())
        te = raw['te']
        other['y'][te] = np.random.default_rng(4).permutation(raw['y'][te])
        self.assertFalse(np.array_equal(raw['y'], other['y']))
        def predict(g):
            d = data.mask(g, .5, 0)
            self.assertTrue((d['y'][te] == -1).all())
            F = inputs(d, ['p3','xEN'])
            return [models.view(d,f,te,0,1,b) for b in (False, True) for f in F.values()]
        for a,b in zip(predict(raw),predict(other)):
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_receiver_flip(self):
        d = data.mask(graph(), 1., 0)
        node = 10
        other = dict(d, y=d['y'].copy())
        other['y'][node] ^= 1
        for cross in (False, True):
            rows = d['rows'] if cross else d['vis']
            # Stratification uses labels. Hold assignment fixed to isolate message leakage.
            assignment = folds(d,rows,0)
            def observe(g):
                def fit(tr,va,state):
                    m = models.lgb.LGBMClassifier(n_estimators=2000,learning_rate=.05,
                        num_leaves=31,subsample=.8,colsample_bytree=.8,metric='average_precision',
                        min_child_samples=20,random_state=state,n_jobs=1,verbose=-1)
                    x,y = g['x'],g['y']
                    m.fit(x[tr],y[tr],eval_set=[(x[va],y[va])],eval_metric='average_precision',
                          callbacks=[models.lgb.early_stopping(100,verbose=False)])
                    return lambda z: models.logit(m.predict_proba(z)[:,1])
                M,E = models.matched(g,rows,g['va'],0,g['x'],fit,cross,assignment)
                self.assertTrue(np.isfinite(M[node]).all())
                np.testing.assert_array_equal(M[node],E[assignment[node]][node])
                return M[node].tobytes()
            self.assertEqual(observe(d), observe(other))


    def test_official_fit_rows(self):
        import scipy.sparse as sp
        import xgboost as xgb
        from unittest.mock import patch
        rng=np.random.default_rng(77)
        i=np.arange(400)
        a=sp.csr_matrix((np.ones(len(i)),(i,(i+1)%len(i))),shape=(len(i),)*2)
        x=rng.normal(size=(400,4)).astype('f')
        x[:,0]=i  # every fit sees the original node ID in column zero
        raw=dict(x=x,R=[a+a.T],deg=[np.full(400,2.)],y=(i%5==0).astype(int),t=None)
        ids=i[:100],i[100:200],i[200:380]
        other=dict(raw,y=raw['y'].copy())
        other['y'][ids[2]]=rng.permutation(raw['y'][ids[2]])
        assert np.any(raw['y']!=other['y'])
        def audit(fit):
            def checked(model,X,y,*args,**kw):
                nonlocal count
                assert kw['eval_set']
                seen=[]
                for features,target in [(X,y),*kw['eval_set']]:
                    q=features[:,0].astype(int)
                    assert np.isin(q,d['rows']).all() and np.array_equal(target,d['y'][q])
                    assert np.isin(target,[0,1]).all()
                    seen.append(q)
                assert not np.intersect1d(seen[0],seen[1]).size
                count+=1
                return fit(model,X,y,*args,**kw)
            return checked
        for part,cls in zip(("t2","rivals"),(models.lgb.LGBMClassifier,xgb.XGBClassifier)):
            count=0
            results=[]
            with patch.object(cls,'fit',audit(cls.fit)):
                for obj in (raw,other):
                    d=data.masked(obj,'toy','semi',ids)
                    assert np.all(d['y'][200:]==-1)
                    results.append(module("baselines").official_compute(d,'toy','semi',50,part,1))
            first,second=results
            assert count>0 and first.keys()==second.keys()
            for k,z in first.items():
                assert np.isfinite(z).all() and z.tobytes()==second[k].tobytes(),k
            print(part,count,'fits + early stops visible only; shuffled test bitwise PASS',*first,flush=True)
