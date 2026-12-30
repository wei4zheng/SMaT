"""Graphs that are available only as GADBench binaries (Reddit and Weibo)."""
import struct
import numpy as np
import scipy.sparse as sp

MAGIC = bytes.fromhex("3fa1b496f0405edd")
WANTED = ('label','feature','train_masks','val_masks','test_masks')


def read(path):
    """Node count, edge list and node fields of an original DGL file.

    The layout is the one read by scripts/gadbench_masks.py. This reader also keeps the
    two COO vectors that hold the edges.
    """
    buf = np.memmap(path,'u1','r')
    pos = 4594  # first COO vector in this DGL version
    n,m = struct.unpack_from('<qq',buf,pos-16)
    assert n == m
    fields,edges = {},[]
    for i in range(32):
        assert buf[pos:pos+8].tobytes() == MAGIC
        nd,code,bits,lanes = struct.unpack_from('<iBBH',buf,pos+24)
        assert nd in (1,2) and lanes == 1 and bits in (8,32,64)
        shape = struct.unpack_from('<'+'q'*nd,buf,pos+32)
        size, = struct.unpack_from('<q',buf,pos+32+8*nd)
        dtype = np.dtype('<'+'iuf'[code]+str(bits//8))
        start = pos+40+8*nd
        assert size == int(np.prod(shape))*dtype.itemsize and start+size <= len(buf)
        a = np.frombuffer(buf,dtype,size//dtype.itemsize,start).reshape(shape)
        if i < 2:
            assert nd == 1 and (not edges or len(a) == len(edges[0])) and 0 <= a.min() <= a.max() < n
            edges.append(np.array(a,np.int64))
        for key in WANTED:
            if buf[pos-len(key):pos].tobytes() == key.encode():
                assert struct.unpack_from('<q',buf,pos-len(key)-8)[0] == len(key)
                assert key not in fields and len(a) == n
                fields[key] = np.array(a)
        if len(fields) == len(WANTED):
            return n,edges,fields
        end = start+size
        gap = buf[end:end+256].tobytes().find(MAGIC)
        assert gap >= 0, (path, end)
        pos = end+gap
    raise ValueError(path)


def graph(path):
    """One undirected relation without self-loops, built like Tolokers and Questions."""
    n,(src,dst),f = read(path)
    a = sp.csr_matrix((np.ones(len(src)),(src,dst)),shape=(n,n))
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1.0
    return dict(x=f['feature'].astype(np.float32),y=f['label'].astype(np.int64),R=[a],t=None,
                deg=[np.asarray(a.sum(1)).ravel()])
