"""Extract official masks from the original binary layout and check alignment."""
import os
import struct
import numpy as np
import argparse
from _package import module

data = module("data")

KEYS, MASKS, DATA = data.KEYS, data.MASKS, data.DATA
MAGIC = bytes.fromhex("3fa1b496f0405edd")


def arrays(name):
    buf = np.memmap(DATA/'gadbench'/'raw'/'datasets'/name, 'u1', 'r')
    pos = 4594  # first COO vector in this DGL version
    n, m = struct.unpack_from('<qq', buf, pos-16)
    assert n == m
    fields = {}
    wanted = ('label','feature','train_masks','val_masks','test_masks')
    for i in range(32):
        assert buf[pos:pos+8].tobytes() == MAGIC
        nd, code, bits, lanes = struct.unpack_from('<iBBH',buf,pos+24)
        assert nd in (1,2) and lanes == 1 and bits in (8,32,64)
        shape = struct.unpack_from('<'+'q'*nd,buf,pos+32)
        size, = struct.unpack_from('<q',buf,pos+32+8*nd)
        dtype = np.dtype('<'+'iuf'[code]+str(bits//8))
        start = pos+40+8*nd
        assert size == int(np.prod(shape))*dtype.itemsize and start+size <= len(buf)
        a = np.frombuffer(buf,dtype,size//dtype.itemsize,start).reshape(shape)
        if i == 0:
            edges = len(a)
        if i < 2:
            assert nd == 1 and len(a) == edges and 0 <= a.min() <= a.max() < n
        for key in wanted:
            if buf[pos-len(key):pos].tobytes() == key.encode():
                assert struct.unpack_from('<q',buf,pos-len(key)-8)[0] == len(key)
                assert key not in fields and len(a) == n
                fields[key] = a
        if len(fields) == len(wanted):
            return edges, fields
        end = start+size
        gap = buf[end:end+256].tobytes().find(MAGIC)
        assert gap >= 0, (name, end)
        pos = end+gap
    raise ValueError(name)


def extract(name):
    print('\n',name,flush=True)
    d = data.official(name)
    local = d['y']
    n = len(local)
    idx = np.random.default_rng(50).choice(n,1000,replace=False)
    if name == 'elliptic':
        with np.load(DATA/name/'elliptic.npz',allow_pickle=False) as z:
            y,t,x = z['y'],z['t'],z['X']
            edges = len(z['src'])
            assert np.array_equal(t,d['t']) and x.shape == (n,166)
            assert np.array_equal(x[:,0],t) and np.all(t[z['src']]==t[z['dst']])
        masks = [np.broadcast_to(((y>=0)&b)[:,None],(n,10))
                 for b in (t<=25,(t>=26)&(t<=34),t>=35)]
        sample = np.c_[x[idx,1:22],x[idx,94:130]]
        transform = 'local X f2-22 + f95-130 vs custom (official uses all 166), time <=25 / 26-34 / >=35'
    else:
        edges,a = arrays(name)
        y,x = a['label'],a['feature']
        masks = [a[k+'_masks'] for k in ('train','val','test')]
        assert all(m.shape == (n,20) and m.max() <= 1 for m in masks)
        transform = 'log1p' if name in ('tfinance','tsocial') else 'identity'
        sample = np.log1p(x[idx]) if transform == 'log1p' else x[idx]
    print('file vs local: nodes',len(y),n,'frauds',int((y==1).sum()),int((local==1).sum()),
          'file edges',edges,'local relation nnz',[a.nnz for a in d['R']], 'file X',x.shape)
    if name in data.BINARY_ONLY:
        print('No separate source: the graph is read from this file, so the label and feature checks compare the file with itself.')
    eligible = y>=0
    start = 3305 if name=='amazon' else 0
    if start:
        print('0..3304 file/local values',np.unique(y[:start]),np.unique(local[:start]),'excluded')
        eligible[:start] = False
    mismatch = np.flatnonzero(y[start:] != local[start:])+start
    if name=='tfinance' and mismatch.tolist()==[27028] and y[27028]==0 and local[27028]==1:
        if not np.array_equal(np.log1p(x),d['x']):
            raise ValueError('T-Finance feature mismatch; stop without reordering')
        print('FAIL label/fraud count: id 27028 official=0 local=1. All 39357 log1p feature rows equal.')
        print('Archive official y unchanged for audit only. Explicit opt-in required for official runs.')
    elif y.shape != local.shape or mismatch.size or (y==1).sum()!=(local==1).sum():
        raise ValueError(f'{name} label alignment failed, stopping without reordering')
    delta = np.abs(sample-d['x'][idx])
    print('labels from',start,'mismatches',len(mismatch),'feature check 1000 rows seed=50',transform,'max abs',np.nanmax(delta))
    if not np.allclose(sample,d['x'][idx],rtol=1e-6,atol=1e-7,equal_nan=True):
        raise ValueError(f'{name} feature alignment failed, stopping without reordering')
    del d
    out = dict(y=y)
    same = True
    print('column  train(n,fraud) valid(n,fraud) test(n,fraud)  proportions of eligible')
    for i in range(masks[0].shape[1]):
        cols = [m[:,i] for m in masks]
        assert np.array_equal(sum(c.astype('u1') for c in cols),eligible), (name,i,'overlap/coverage')
        counts = []
        for k,c in zip(KEYS,cols):
            q = np.flatnonzero(c).astype('i4')
            out[f'{k}_{i}'] = q
            counts.append((len(q),int((y[q]==1).sum())))
            if 0<i<10:
                same &= np.array_equal(q,out[k+'_0'])
        print(f'{i:02}',*counts,*(f'{v/eligible.sum():.5%}' for v,_ in counts),
              'disjoint+complete', '20+80 / 20+80' if i>=10 and counts[:2]==[(100,20)]*2 else '')
        assert i<10 or counts[:2]==[(100,20)]*2
    print('full 0-9 identical:',same)
    f = MASKS/f'{name}.npz'
    tmp = f.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp,**out)
    with np.load(tmp,allow_pickle=False) as z:
        assert set(z.files)==set(out) and all(np.array_equal(z[k],v) for k,v in out.items())
    tmp.replace(f)
    print('verified',f,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=data.NAMES)
    args = parser.parse_args()
    MASKS.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        extract(name)
