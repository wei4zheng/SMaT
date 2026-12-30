"""Fit components, run synthetic checks, or explicitly score saved runs."""
import argparse
import json
import os
import sys
import unittest
from pathlib import Path
from time import perf_counter as clock

from _package import BASE, module
if not __debug__:
    raise RuntimeError("Assertions required")
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
data, models, baselines = map(module, ("data","models","baselines"))
inputs = module("features").inputs

PARTS = ['t2','gpu','rivals','old','ablate']
RIVALS = ['lgb','xgb','sage','bwgnn','dpf','pref']


def tasks(a):
    if a.setting == "custom":
        for n,r in data.ALL:
            if n in a.only and (not a.rates or r in a.rates):
                for seed in a.seeds:
                    yield n,r,seed,parts(n,r)
    else:
        for n in a.only:
            if n not in data.NAMES or (n in ("elliptic",)+data.BINARY_ONLY and a.setting == "semi"):
                raise ValueError(n)
            count = 5 if a.setting == "full" or n == "tsocial" else 10
            # Full trials 5-9 are selected explicitly (Table 7). They are not run on T-Social and Elliptic.
            limit = 10 if a.setting == "full" and n not in ("tsocial","elliptic") else count
            for i in range(count) if a.trials is None else a.trials:
                if i not in range(limit):
                    raise ValueError(i)
                yield n,a.setting,i,['t2','rivals']


def path(n,r,i,p):
    if isinstance(r,str):
        return data.ROOT / 'preds_gadbench' / f'{n}_{r}_t{i}_{p}.npz'
    return data.ROOT / 'preds_confirm40' / f'{n}_{r}_s{i}_{p}.npz'


def prepare(n,r,i,accept):
    if isinstance(r,str):
        if n == 'tfinance' and not accept:
            raise ValueError('Use --accept-official-tfinance for official label 0 at node 27028')
        with np.load(data.MASKS / f'{n}.npz',allow_pickle=False) as z:
            ids = data.split(z,r,i)
        raw = data.official(n)
        d = data.masked(raw,n,r,ids)
        if n == 'tfinance' and d['y'][27028] >= 0:
            assert d['y'][27028] == 1
            d['y'][27028] = 0
        return d
    return data.mask(data.load(n,i,1.),r,i)


def run(a,plan):
    for n,r,i,available in plan:
        for p in available if a.part == 'all' else [a.part]:
            if p not in available:
                continue
            file = path(n,r,i,p)
            if file.exists():
                print('skip',file.name)
                continue
            file.parent.mkdir(exist_ok=True,parents=True)
            start = clock()
            if p == 'old':
                d = data.mask(data.load(n,i,1.),r,i,True)
            else:
                d = prepare(n,r,i,a.accept_official_tfinance)
            if isinstance(r,str):
                z = baselines.official_compute(d,n,r,50+i,p,a.jobs)
                meta = dict(tr=d['tr'],va=d['va'],te=d['te'],seed=50+i)
            else:
                z = compute(d,n,r,i,p,a.jobs)
                meta = dict(vt=d['vis'],vv=d['va'],te=d['te'])
            sec = clock()-start
            tmp = file.with_suffix(f'.{os.getpid()}.tmp.npz')
            np.savez(tmp,**z,**meta,sec=sec)
            tmp.replace(file)
            print(file.name, round(sec,3), flush=True)
            del d,z,meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='cmd',required=True)
    sub.add_parser('check')
    for cmd in ('run','report'):
        parser = sub.add_parser(cmd)
        parser.add_argument('--setting',choices=['custom','full','semi'],default='custom')
        parser.add_argument('--only',nargs='+',required=True)
        parser.add_argument('--rates',type=float,nargs='+')
        parser.add_argument('--seeds',type=int,nargs='+',default=list(range(40,45)))
        parser.add_argument('--trials',type=int,nargs='+')
        parser.add_argument('--accept-official-tfinance',action='store_true')
        if cmd == 'run':
            parser.add_argument('--jobs',type=int,default=4)
            parser.add_argument('--part',choices=PARTS+['all'],default='t2')
    a = cli.parse_args()
    if a.cmd == 'check':
        tests = unittest.defaultTestLoader.discover(str(BASE / 'tests'))
        sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())
    plan = list(tasks(a))
    if not plan or set(a.only) != {t[0] for t in plan}:
        cli.error('Selection outside experiment plan')
    if a.cmd == 'run':
        if a.jobs < 1 or not any(a.part == 'all' or a.part in ps for _,_,_,ps in plan):
            cli.error('Invalid worker count or unavailable component')
        run(a,plan)
    else:
        report(a,plan)


def parts(n,r):
    return PARTS[:3] + (['old'] if r<1 else []) + (
        ['ablate'] if n=='yelpchi' or (r<1 and n!='tsocial') else [])


def compute(D,n,r,s,p,j):
    assert np.array_equal(np.flatnonzero(D['y']>=0),D['rows'])
    if p=='gpu':
        return baselines.nets(D,n,s,False)
    if p=='rivals':
        return baselines.rivals(D,n,r,s,j)
    F=inputs(D,['p3','xEN'])
    if p=='ablate':
        return models.ablate(D,F,n,r,s,j)
    out={}
    for mode in ('AB' if p=='t2' else 'A'):
        for k,f in F.items():
            out[mode+k]=models.view(D,f,D['te'],s,j,mode=='B')
    if p=='old':
        out.update(baselines.nets(D,n,s,True),xgb=baselines.xgbgraph(D,s,j)[1])
    return out


def read(n,r,s):
    data={}
    for p in parts(n,r):
        with np.load(path(n,r,s,p),allow_pickle=False) as f:
            d={k:f[k] for k in f.files}
        keys={'t2':['Ap3','AxEN','Bp3','BxEN'],
              'gpu':['sage']+(['bwgnn'] if n!='tsocial' else []),
              'old':['Ap3','AxEN','sage','xgb'],
              'rivals':['lgb','xgb']+([] if n=='tsocial' and r==1 else ['Bxgb'])+(['dpf'] if n!='tsocial' else [])+
                  (['skip'] if n=='tsocial' and r==1 and 'skip' in d else ['pref']),
              'ablate':(['a3p3','a3xEN','a4p3','a4xEN']+[f'a{i}' for i in range(5,11)]
                        if r<1 else [])+(['a11'] if n=='yelpchi' else [])}[p]
        if set(d)!=set(keys+['vt','vv','te','sec']):
            raise ValueError(path(n,r,s,p))
        if 'skip' in d and str(d['skip']) not in ('skipped: over two hours','skipped: out of memory'):
            raise ValueError('invalid skip')
        for k in keys:
            if k=='skip': continue
            length=len(d['te'])+len(d['vv'])+(len(d['vt']) if k.startswith(('B','a')) else 0)
            if d[k].shape!=(length,) or not np.isfinite(d[k]).all():
                raise ValueError((n,r,s,p,k))
        data[p]=d
        for k in (['vt','te'] if p=='old' else ['vt','vv','te']):
            if not np.array_equal(d[k],data['t2'][k]):
                raise ValueError((p,k))
    return data


def score(data,s,ytest,ydev):
    T=data['t2']
    rows=np.union1d(T['vt'],T['vv'])
    ap,weights={},{}
    def add(name,*z,idx=None):
        if len(z)==1:
            ap[name]=float(models.AP(ytest,z[0][-len(ytest):]))
        else:
            _,ap[name],weights[name]=models.fuse(np.r_[ydev[idx],ytest],z,len(idx))
    for k in RIVALS+['Bxgb']:
        d=data['gpu'] if k in ('sage','bwgnn') else data['rivals']
        if k in d: add(k,d[k])
    add('a1',T['Bp3'])
    add('a2',T['BxEN'])
    add('T2',T['Bp3'],T['BxEN'],idx=rows)
    add('T2-A',T['Ap3'],T['AxEN'],idx=T['vv'])
    add('M',T['Ap3'],data['gpu']['sage'],T['AxEN'],idx=T['vv'])
    add('W',T['Ap3'],data['gpu']['sage'],idx=T['vv'])
    if 'old' in data:
        d=data['old']
        add('T2-A_old',d['Ap3'],d['AxEN'],idx=d['vv'])
        add('M_old',d['Ap3'],d['sage'],d['AxEN'],idx=d['vv'])
        add('xgb_old',d['xgb'])
    if 'ablate' in data:
        d=data['ablate']
        for k in ('a3','a4'):
            if k+'p3' in d: add(k,d[k+'p3'],d[k+'xEN'],idx=rows)
        if 'a5' in d: add('a5',d['a5'])
        for i in range(6,12):
            k=f'a{i}'
            if k in d: add(k,T['Bp3'],d[k],idx=rows)
    return dict(seed=s,ap=ap,weights=weights,seconds={p:float(d['sec']) for p,d in data.items()},
                pref_skip=str(data['rivals'].get('skip','')),train=len(T['vt']),valid=len(T['vv']))


def summary(records):
    names=sorted(set.intersection(*(set(rec['ap']) for rec in records)))
    means={k:float(np.mean([rec['ap'][k] for rec in records])) for k in names}
    wins={k:sum(rec['ap']['T2']>rec['ap'][k] for rec in records) for k in names}
    return dict(mean=means,wins=wins,records=records)


def official_score(record,y,i):
    (tr,va,te),z,seconds=record
    yt=y[te]
    ap,weights={},{}
    for mode,idx in [('B',np.union1d(tr,va)),('A',va)]:
        k='T2-'+mode
        _,ap[k],weights[k]=models.fuse(np.r_[y[idx],yt],[z[mode+'p3'],z[mode+'xEN']],len(idx))
    for k,key in zip(('p3 EF','xEN EF','XGB-Graph','XGB-Graph-B'),('Bp3','BxEN','xgb','Bxgb')):
        if key in z:
            ap[k]=float(models.AP(yt,z[key][-len(te):]))
    return dict(trial=i,seed=50+i,ap=ap,weights=weights,seconds=seconds)


def official_summary(records):
    values={k:[r['ap'][k] for r in records] for k in records[0]['ap']}
    mean={k:float(np.mean(v)) for k,v in values.items()}
    std={k:float(np.std(v,ddof=0)) for k,v in values.items()}
    comparisons={}
    for model in ('T2-B','T2-A'):
        comparisons[model]={}
        for k,v in values.items():
            if model==k:
                continue
            signs=['W' if a>b else 'L' if a<b else 'T' for a,b in zip(values[model],v)]
            comparisons[model][k]=dict(by_trial=signs,wins=signs.count('W'),losses=signs.count('L'),ties=signs.count('T'))
    return dict(mean=mean,std=std,records=records,comparisons=comparisons)




def official_read(n,s,i,expected):
    data_keys = ("tr","va","te")
    data={}
    seconds={}
    for p in ('t2','rivals'):
        f=path(n,s,i,p)
        names=['Ap3','AxEN','Bp3','BxEN'] if p=='t2' else (
            ['xgb'] if (n,s)==('tsocial','full') else ['xgb','Bxgb'])
        with np.load(f,allow_pickle=False) as z:
            if set(z.files)!=set((*data_keys,'sec','seed',*names)) or int(z['seed'])!=50+i:
                raise ValueError(f)
            ids=tuple(z[k] for k in data_keys)
            if expected is None:
                expected=ids
            for q,ref in zip(ids,expected):
                if q.dtype.kind!='i' or q.ndim!=1 or not len(q) or q[0]<0 or not np.all(np.diff(q)>0) or not np.array_equal(q,ref):
                    raise ValueError((f,'split'))
            tr,va,te=ids
            if len(np.unique(np.concatenate(ids)))!=sum(map(len,ids)):
                raise ValueError((f,'overlap'))
            seconds[p]=float(z['sec'])
            assert np.isfinite(seconds[p]) and seconds[p]>=0
            for k in names:
                v=z[k]
                length=len(va)+len(te)+(len(tr) if k.startswith('B') else 0)
                if v.shape!=(length,) or not np.isfinite(v).all():
                    raise ValueError((f,k))
                data[k]=v
    return ids,data,seconds

def report(a,plan):
    """Only this command consumes held-out outcomes for scoring."""
    groups = {}
    if any(n == 'tfinance' and r in ('full','semi') for n,r,_,_ in plan) and not a.accept_official_tfinance:
        raise ValueError('Use --accept-official-tfinance to use the benchmark labels')
    for n,r,i,_ in plan:
        if isinstance(r,str):
            with np.load(data.MASKS / f'{n}.npz',allow_pickle=False) as archive:
                ids = data.split(archive,r,i)
                record = official_read(n,r,i,ids)
                row = official_score(record,archive['y'],i)
        else:
            records = read(n,r,i)
            raw = data.load(n,i,1.)
            for p in ('t2','old'):
                if p in records:
                    d = data.mask(raw,r,i,p=='old')
                    for k,key in (('vt','vis'),('vv','va'),('te','te')):
                        if not np.array_equal(records[p][k],d[key]):
                            raise ValueError((n,r,i,p,k))
                    del d
            row = score(records,i,raw['y'][raw['te']],raw['y'])
            del raw,records
        groups.setdefault(f'{n}:{r}',[]).append(row)
    result = {}
    for key,rows in groups.items():
        result[key] = summary(rows) if a.setting == 'custom' else official_summary(rows)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
