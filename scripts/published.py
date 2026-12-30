"""Compare saved runs on the ten released full GADBench splits with the per-run results released for FraudGNAM.

This produces the paired comparison behind Table 7. It reads the logits written by
`run.py run --setting full --trials 0 ... 9` and the files results/fraudgnam_refined_<graph>.json
of the FraudGNAM repository. Run k of FraudGNAM is paired with trial k here (same split).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import run
from _package import module

data, models = module("data"), module("models")
GRAPHS = ("yelp","amazon","tfinance","tolokers","questions","reddit","weibo")
TRIALS = range(10)
METRICS = ("AUPRC","AUROC","RecK")
MODELS = ("T2-B","T2-A","p3 EF","xEN EF","XGB-Graph","XGB-Graph-B")


def metrics(y,s):
    k = int(y.sum())
    top = s.argsort()[-k:]  # GADBench Recall@K, K = number of test frauds
    return dict(AUPRC=float(models.AP(y,s)),AUROC=float(roc_auc_score(y,s)),RecK=float(y[top].sum()/k))


def trial(n,i,archive):
    y = archive['y'].astype(np.int64)
    (tr,va,te),z,_ = run.official_read(n,'full',i,data.split(archive,'full',i))
    yt = y[te]
    out = {}
    for mode,idx in (('B',np.union1d(tr,va)),('A',va)):
        Z = [z[mode+'p3'],z[mode+'xEN']]
        _,ap,w = models.fuse(np.r_[y[idx],yt],Z,len(idx))
        s = sum(q*v[len(idx):] for q,v in zip(np.asarray(w,np.float64),Z))
        out['T2-'+mode] = metrics(yt,s)
        assert abs(out['T2-'+mode]['AUPRC']-ap) < 1e-9
    for k,key in (('p3 EF','Bp3'),('xEN EF','BxEN'),('XGB-Graph','xgb'),('XGB-Graph-B','Bxgb')):
        out[k] = metrics(yt,z[key][-len(te):])
    return out


def released(folder,n):
    j = json.loads((folder/f'fraudgnam_refined_{n}.json').read_text(encoding='utf8'))
    assert j['dataset'] == n and j['trials'] == 10 and j['seeds'] == [3407+10*t for t in TRIALS]
    return dict(AUPRC=j['pre_per_trial'],AUROC=j['auc_per_trial'],RecK=j['rec_per_trial'])


def paired(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    signs = ['W' if x > y else 'L' if x < y else 'T' for x,y in zip(a,b)]
    p = 1.0 if np.all(a == b) else float(wilcoxon(a,b,alternative='two-sided').pvalue)
    return dict(diff=float(np.mean(a-b)),p=p,wins=signs.count('W'),losses=signs.count('L'),ties=signs.count('T'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fraudgnam',type=Path,required=True,help='results folder of the FraudGNAM repository')
    cli.add_argument('--only',nargs='+',choices=GRAPHS,default=list(GRAPHS))
    cli.add_argument('--accept-official-tfinance',action='store_true')
    a = cli.parse_args()
    if 'tfinance' in a.only and not a.accept_official_tfinance:
        cli.error('Use --accept-official-tfinance to use the benchmark labels')
    result = {}
    for n in a.only:
        with np.load(data.MASKS/f'{n}.npz',allow_pickle=False) as archive:
            rows = [trial(n,i,archive) for i in TRIALS]
        values = {m:{k:[r[m][k] for r in rows] for k in METRICS} for m in MODELS}
        fg = released(a.fraudgnam,n)
        result[n] = dict(
            mean={m:{k:float(np.mean(v)) for k,v in d.items()} for m,d in values.items()},
            std={m:{k:float(np.std(v,ddof=0)) for k,v in d.items()} for m,d in values.items()},
            values=values,
            fraudgnam_mean={k:float(np.mean(v)) for k,v in fg.items()},
            paired_fraudgnam={m:{k:paired(values[m][k],fg[k]) for k in METRICS} for m in ('T2-B','T2-A')})
    print(json.dumps(result,indent=1,allow_nan=False))


if __name__ == '__main__':
    main()
