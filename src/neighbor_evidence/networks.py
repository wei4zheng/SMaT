"""GraphSAGE and BWGNN reimplemented from the papers.
Local settings: 64 channels, dropout 0.2 for SAGE, filter order 2 for BWGNN,
AdamW with a 35-epoch patience and class weighting. Large graph SAGE uses
eight gradient accumulation chunks. The sparse backward uses cached transposes.
"""
import math
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import average_precision_score as AP

DEV = torch.device("cuda")


class Pair:
    """Sparse matrix with its transpose, so that the backward pass needs no re-sorting."""

    def __init__(self, a, *, device=None):
        self.f, self.b = (self.csr(m, device=device) for m in (a.tocsr(), a.T.tocsr()))

    @staticmethod
    def csr(m, *, device=None):
        return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int32)), torch.from_numpy(m.indices.astype(np.int32)),
                                       torch.from_numpy(m.data.astype(np.float32)), size=m.shape, device=DEV if device is None else device)


class SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, x):
        ctx.p = p
        return p.f @ x

    @staticmethod
    def backward(ctx, g):
        return None, ctx.p.b @ g


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def standardize_train_only(raw_features: np.ndarray, train_indices: np.ndarray) -> np.ndarray:
    """Use finite training values only."""
    raw = np.asarray(raw_features, dtype=np.float64)
    finite = np.isfinite(raw)
    observed = finite.copy()
    mask = np.zeros(len(raw), dtype=bool)
    mask[train_indices] = True
    observed[~mask] = False
    counts = observed.sum(axis=0)
    sums = np.where(observed, raw, 0.0).sum(axis=0)
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    centred = np.where(observed, raw - mean, 0.0)
    var = np.divide((centred**2).sum(axis=0), counts, out=np.ones_like(sums), where=counts > 0)
    std = np.sqrt(var)
    scale = np.where(std >= 1e-6, std, 1.0)
    values = np.where(finite, (raw - mean) / scale, 0.0)
    return values.astype(np.float32)


def build_union_adj(relations: list[sp.csr_matrix]) -> sp.csr_matrix:
    acc = relations[0].copy()
    for rel in relations[1:]:
        acc = acc + rel
    acc = acc.tocsr()
    acc.data[:] = 1.0
    acc.setdiag(0.0)
    acc.eliminate_zeros()
    return acc


def normalize_row(adj: sp.csr_matrix) -> sp.csr_matrix:
    a = adj.tocsr().copy()
    a.setdiag(0.0)
    a.eliminate_zeros()
    deg = np.asarray(a.sum(axis=1)).reshape(-1)
    d_inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
    return (sp.diags(d_inv) @ a).tocsr()


def normalize_sym(adj: sp.csr_matrix) -> sp.csr_matrix:
    n = adj.shape[0]
    a_hat = (adj + sp.eye(n, format="csr", dtype=np.float32)).tocsr()
    deg = np.asarray(a_hat.sum(axis=1)).reshape(-1)
    d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    d_mat = sp.diags(d_inv_sqrt)
    return (d_mat @ a_hat @ d_mat).tocsr()


class GraphSAGEModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.self1 = nn.Linear(in_dim, hidden_dim)
        self.neigh1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.neigh2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_row: torch.Tensor) -> torch.Tensor:
        h = self.self1(x) + SpMM.apply(adj_row, self.neigh1(x))
        h = self.drop(F.gelu(self.norm1(h)))
        h = self.self2(h) + SpMM.apply(adj_row, self.neigh2(h))
        h = self.drop(F.gelu(self.norm2(h)))
        return self.head(h).squeeze(-1)


class BWGNN(nn.Module):
    def __init__(self, d, h=64, C=2):
        super().__init__()
        self.C, self.inp = C, nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(h * (C + 1), h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x, S):
        h, z = self.inp(x), 0
        for s in S:
            mul = lambda v: SpMM.apply(s, v)
            b = []
            for p in range(self.C + 1):
                v = h
                for _ in range(self.C - p):
                    v = (v + mul(v)) / 2
                for _ in range(p):
                    v = (v - mul(v)) / 2
                b.append(v * (math.factorial(self.C + 1) / (math.factorial(p) * math.factorial(self.C - p)) / 2))
            z = z + torch.cat(b, 1)
        return self.out(z).squeeze(1)


def train(make, score, D, seed, lr, batch=None, epochs=250, patience=35):
    """score(model, ids) -> logits. Returns validation and test probabilities at the best validation epoch."""
    set_all_seeds(seed)
    m = make().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    y, rows, va = D["y"], D["vis"], D["va"]
    w = torch.tensor([float((y[rows] == 0).sum() / (y[rows] == 1).sum())], device=DEV)
    t, ids = torch.from_numpy((y == 1).astype(np.float32)).to(DEV), torch.from_numpy(rows).to(DEV)
    ev = lambda q: np.concatenate([torch.sigmoid(score(m, i)).cpu().numpy() for i in torch.from_numpy(q).to(DEV).split(batch or len(q))])
    best, keep, bad = -1.0, None, 0
    for _ in range(epochs):
        m.train()
        for i in (ids[torch.randperm(len(ids), device=DEV)].split(batch) if batch else [ids]):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(score(m, i), t[i], pos_weight=w).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            s = AP(y[va], ev(va))
        if s > best + 1e-6:
            best, keep, bad = s, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(keep)
    m.eval()
    with torch.no_grad():
        return best, np.concatenate([ev(va), ev(D["te"])])


def jobs(D, names):
    """name -> (make, score, batch)."""
    std = lambda f: torch.from_numpy(standardize_train_only(np.nan_to_num(f), D.get("scale", D["tr"]))).float().to(DEV)
    x, r = std(D["x"]), len(D["R"])
    d, J, pair = x.shape[1], {}, Pair
    if "sage" in names:
        a = pair(normalize_row(build_union_adj(D["R"])))
        J["sage"] = (lambda: GraphSAGEModel(d, 64), lambda m, i: m(x, a)[i], None)
    if "bwgnn" in names:
        S = [pair(normalize_sym(q)) for q in D["R"]]
        J["bwgnn"] = (lambda: BWGNN(d), lambda m, i: m(x, S)[i], None)
    return {k: J[k] for k in names if k in J}


def sage(D, seed, max_epochs=250, patience=35, chunk=400_000, *, train_chunks: int = 1):
    """GraphSAGEModel(d, 64) of the baselines, full batch, AdamW 1e-3, early stopping on validation AUPRC."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    y, rows, va = D["y"], D["vis"], D["va"]
    if not 1 <= train_chunks <= len(rows):
        raise ValueError("train_chunks must be between 1 and the number of training rows")
    P = normalize_row(D["R"][0])
    xs = standardize_train_only(D["x"], D["scale"])
    ax = torch.from_numpy((P @ xs).astype(np.float32)).to(DEV)
    x = torch.from_numpy(xs).to(DEV)

    def block(idx):
        """Rows idx of the propagation matrix on the nodes they touch; idx themselves come first."""
        a = P[idx]
        nb = np.setdiff1d(np.unique(a.indices), idx)
        pos = np.empty(len(y), np.int64)
        pos[idx], pos[nb] = np.arange(len(idx)), len(idx) + np.arange(len(nb))
        m = sp.csr_matrix((a.data, pos[a.indices], a.indptr), shape=(len(idx), len(idx) + len(nb)))
        m.sort_indices()
        if train_chunks > 1:
            return Pair(m, device="cpu"), torch.from_numpy(np.concatenate([idx, nb])), len(idx)
        return Pair(m), torch.from_numpy(np.concatenate([idx, nb])).to(DEV), len(idx)

    if train_chunks > 1:  # raise OOM (and free the cache) instead of spilling into shared memory
        torch.cuda.set_per_process_memory_fraction(0.85)
    set_all_seeds(seed)
    m = GraphSAGEModel(x.shape[1], 64).to(DEV)
    layer1 = lambda i: m.drop(F.gelu(m.norm1(m.self1(x[i]) + m.neigh1(ax[i]))))

    def forward(b):
        adj, idx, n = b
        if train_chunks > 1:
            # Windows falls back to shared system memory instead of raising OOM, so the caching allocator never
            # releases blocks sized for the previous chunk; release them here (memory only, no effect on results).
            torch.cuda.empty_cache()
            # SpMM retains this temporary pair through backward. Keep the cached block on CPU.
            adj = copy.copy(adj)
            adj.f, adj.b = adj.f.to(DEV), adj.b.to(DEV)
            idx = idx.to(DEV)
        h = torch.cat([checkpoint(layer1, i, use_reentrant=False) if m.training else layer1(i) for i in idx.split(chunk)])
        g = m.self2(h[:n]) + SpMM.apply(adj, m.neigh2(h))
        return m.head(m.drop(F.gelu(m.norm2(g)))).squeeze(-1)

    def score(blocks):
        m.eval()
        with torch.no_grad():
            return np.concatenate([(forward(b).double() - math.log(w)).cpu().numpy() for b in blocks])

    w = float((y[rows] == 0).sum() / (y[rows] == 1).sum())
    t, pw = torch.from_numpy((y[rows] == 1).astype(np.float32)).to(DEV), torch.tensor([w], device=DEV)
    if train_chunks == 1:
        train, val = block(rows), [block(q) for q in np.array_split(va, max(1, len(va) // chunk))]
    else:
        train = [block(q) for q in np.array_split(rows, train_chunks)]
        targets = t.split([b[2] for b in train])
        val = [block(q) for q in np.array_split(va, max(1, len(va) // chunk))]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad, t_start = -1.0, None, 0, time.perf_counter()
    for e in range(max_epochs):
        m.train()
        opt.zero_grad()
        if train_chunks == 1:
            F.binary_cross_entropy_with_logits(forward(train), t, pos_weight=pw).backward()
        else:
            for b, target in zip(train, targets):
                (F.binary_cross_entropy_with_logits(forward(b), target, pos_weight=pw)
                 * len(target) / len(rows)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        ap = AP(y[va], score(val))
        if train_chunks > 1 and (e + 1) % 5 == 0:  # progress only; no effect on training
            print(f"  sage seed {seed} epoch {e + 1}: validation AUPRC {ap:.4f}, {time.perf_counter() - t_start:.0f}s, "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if ap > best + 1e-6:
            best, state, bad = ap, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    zv = score(val)
    del val, train
    torch.cuda.empty_cache()
    zt = np.concatenate([score([block(q)]) for q in np.array_split(D["te"], max(1, len(va) // chunk))])
    return np.clip(np.concatenate([zv, zt]), -10, 10), e + 1
