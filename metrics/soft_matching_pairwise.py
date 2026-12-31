"""Two problems in `soft_matching`, and how this metric handles them.

1. `soft_matching` predicts each brain unit as a weighted sum of the
   model units matched to it, and scores that sum. The parts of the
   model units' responses that are unrelated to the brain unit average
   out in the sum, so the score rises with the number of model units per
   brain unit, even when no single model unit correlates well with it.
   Here each matched pair is scored separately: a brain unit's score is
   the mean of its test-image correlations with its matched model units,
   weighted by the plan. This mean cannot exceed the largest of those
   correlations.

2. `soft_matching` computes an entropy-regularized (Sinkhorn) plan and
   chooses the regularization strength on held-out images. Strong
   regularization gives every model unit nearly the same share of each
   brain unit, so the plan no longer matches units. In simulations, the
   weighted sum from that plan predicts best, so the search can choose
   it. With cross-validation, the held-out images used for this choice
   are also in the test folds. Here the plan is the exact
   optimal-transport plan (cost 1 - Pearson r on the training images,
   equal mass per unit), so there is no regularization strength to
   choose.
"""
import contextlib
import time

import ot
import torch
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import minimum_spanning_tree
from typing import Dict, Optional, Union
from sklearn.model_selection import KFold, StratifiedKFold

from .base import BaseMetric

try:  # scipy >= 1.15 bundles the HiGHS binding (private module)
    from scipy.optimize._highspy._core import (
        _Highs, HighsBasis, HighsBasisStatus, HighsLp, HighsModelStatus,
        MatrixFormat, kHighsInf)
except ImportError:
    _Highs = None

try:  # ships with PyTorch on Linux; fuses the Sinkhorn passes
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_U32 = 2.0 ** -24  # unit roundoff of float32

# (epsilon, iterations) of the Sinkhorn passes that price the start list
_SINKHORN = ((0.1, 20), (0.05, 20), (0.02, 30), (0.01, 30), (0.005, 50))


def _zscore(X, units_first=False, chunk=8192):
    # z-scores of the columns (units) of X (images x units), in float64.
    # Constant columns get z-scores of 0, i.e. correlation 0 with
    # everything. Built a block of units at a time (same numbers as for
    # the whole array); units_first returns the transpose, units x
    # images.
    X = np.asarray(X)
    n, m = X.shape
    Z = np.empty((m, n) if units_first else (n, m))
    for s in range(0, m, chunk):
        B = np.array(X[:, s:s + chunk], dtype=np.float64)
        std = B.std(axis=0)
        ok = std > 0
        B -= B.mean(axis=0)
        B /= np.where(ok, std, 1.0)
        B[:, ~ok] = 0.0
        if units_first:
            Z[s:s + chunk] = B.T
        else:
            Z[:, s:s + chunk] = B
    return Z


def _tie_groups(Z, decimals=8, chunk=8192):
    # Groups of units (rows of Z, units x images) with the same z-scored
    # profile, i.e. responses that are equal up to scale and offset
    # (constant units form one group). Returns the first unit of each
    # group, each unit's group, and the group sizes; groups are numbered
    # in order of their first unit.
    #
    # Profiles are rounded to `decimals` and read as integers, which are
    # hashed with random 64-bit multipliers. Integer arithmetic wraps
    # exactly, so equal profiles always get equal hashes; units sharing
    # a hash are then checked to be equal.
    m, n = Z.shape
    scale = 10.0 ** decimals
    mult = np.random.default_rng(0).integers(
        -2 ** 62, 2 ** 62, size=(n, 2), dtype=np.int64) | 1
    h = np.empty((m, 2), dtype=np.int64)
    with np.errstate(over="ignore"):
        for s in range(0, m, chunk):
            h[s:s + chunk] = np.rint(Z[s:s + chunk] * scale).astype(
                np.int64) @ mult
    key = h.view([("a", np.int64), ("b", np.int64)]).ravel()
    _, first, group, count = np.unique(key, return_index=True,
                                       return_inverse=True,
                                       return_counts=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    first, count, group = first[order], count[order], rank[group.ravel()]
    dup = np.nonzero(first[group] != np.arange(m))[0]
    for s in range(0, len(dup), chunk):
        i = dup[s:s + chunk]
        if not np.array_equal(np.rint(Z[i] * scale),
                              np.rint(Z[first[group[i]]] * scale)):
            raise RuntimeError("Soft matching: hash collision while "
                               "grouping tied units.")
    return first, group, count


def _expand(plan, group_x, count_x, group_y, count_y):
    # Plan between groups -> plan between units, each group's mass split
    # equally among its members.
    plan = plan.tocoo()
    g, h, val = plan.row, plan.col, plan.data
    order_x = np.argsort(group_x, kind="stable")
    order_y = np.argsort(group_y, kind="stable")
    start_x = np.concatenate([[0], np.cumsum(count_x)])
    start_y = np.concatenate([[0], np.cumsum(count_y)])
    size = count_x[g] * count_y[h]
    e = np.repeat(np.arange(len(g)), size)
    k = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
    width = count_y[h][e]
    rows = order_x[start_x[g[e]] + k // width]
    cols = order_y[start_y[h[e]] + k % width]
    return sp.csr_matrix(((val / size)[e], (rows, cols)),
                         shape=(len(group_x), len(group_y)))


def _north_west_corner(supply, demand):
    # Support of the north-west-corner plan for integer marginals: a
    # feasible start, so the restricted LP is never infeasible.
    cs, cd = np.cumsum(supply), np.cumsum(demand)
    starts = np.concatenate([[0], np.union1d(cs, cd)[:-1]])
    return (np.searchsorted(cs, starts, side="right"),
            np.searchsorted(cd, starts, side="right"))


class _Units:
    # z-scores (units x images) for the passes over pairs. Each
    # precision sits on the device if it fits in `budget` bytes;
    # otherwise it stays in host memory and is sent a block of units at
    # a time.

    def __init__(self, Z, device, budget=np.inf):
        self.m, self.n = Z.shape
        self.device = torch.device(device)
        z64 = torch.from_numpy(Z)
        if self.device.type == "cpu" or Z.size * 12 <= budget:
            self.z64 = z64.to(self.device)
            self.z32 = self.z64.float()
        else:
            self.z64 = z64
            if Z.size * 4 <= budget:
                self.z32 = torch.empty(Z.shape, dtype=torch.float32,
                                       device=self.device)
                for s in range(0, self.m, 65536):
                    self.z32[s:s + 65536] = z64[s:s + 65536].to(
                        self.device).float()
            else:
                self.z32 = z64.float()

    def block(self, s, e, double=False):
        return (self.z64 if double else self.z32)[s:e].to(self.device)

    def rows(self, i):
        # float64 rows i, on the device
        i = torch.from_numpy(i)
        if self.z64.device.type == self.device.type:
            return self.z64[i.to(self.device)]
        return self.z64[i].to(self.device)


def _top_pairs(X, Y, u, v, k_row, k_col, threshold, chunk, double=False,
               max_keys=None):
    # One pass over all pairs (i, j) with s_ij = r_ij + u_i + v_j, a
    # block of source units at a time. Returns the keys i * ny + j of
    # each row's k_row and each column's k_col largest s_ij above
    # `threshold`, and the number of pairs above it. With max_keys,
    # returns instead every pair above `threshold`, or None if there are
    # more than max_keys.
    nx, ny = X.m, Y.m
    y = Y.z64 if double else Y.z32
    keys, count = [], 0
    if max_keys is None:
        k_row, k_col = min(k_row, ny), min(k_col, nx)
        best_s = y.new_full((0, ny), -np.inf)
        best_i = torch.zeros((0, ny), dtype=torch.long, device=y.device)
    for s in range(0, nx, chunk):
        S = X.block(s, s + chunk, double) @ y.T / X.n \
            + u[s:s + chunk, None] + v[None]
        above = S > threshold
        count += int(above.sum())
        if max_keys is not None:
            if count > max_keys:
                return None, count
            i, j = above.nonzero(as_tuple=True)
            keys.append(((i + s) * ny + j).cpu().numpy())
            continue
        val, j = torch.topk(S, k_row, dim=1)
        i = torch.arange(s, s + S.shape[0], device=S.device)[:, None]
        ok = val > threshold
        keys.append((i.expand_as(j)[ok] * ny + j[ok]).cpu().numpy())
        val, i = torch.topk(S, min(k_col, S.shape[0]), dim=0)
        best_s = torch.cat([best_s, val])
        best_i = torch.cat([best_i, i + s])
        if best_s.shape[0] > k_col:
            best_s, keep = torch.topk(best_s, k_col, dim=0)
            best_i = torch.gather(best_i, 0, keep)
    if max_keys is None:
        j = torch.arange(ny, device=y.device)[None].expand_as(best_i)
        ok = best_s > threshold
        keys.append((best_i[ok] * ny + j[ok]).cpu().numpy())
    return np.unique(np.concatenate(keys)), count


def _pair_r(X, Y, rows, cols):
    # Pearson r of the listed pairs (z-scored units), float64, as numpy.
    out = np.empty(len(rows))
    step = max(1024, 2 ** 25 // X.n)
    for s in range(0, len(rows), step):
        out[s:s + step] = ((X.rows(rows[s:s + step])
                            * Y.rows(cols[s:s + step])).sum(1)
                           / X.n).cpu().numpy()
    return out


if triton is not None:
    @triton.jit
    def _row_lse(R, g, logb, out, ny, stride, inv_eps,
                 BLOCK_N: tl.constexpr):
        # out[i] = log sum_j exp((R[i, j] + g[j]) * inv_eps + logb[j])
        i = tl.program_id(0)
        row = R + i.to(tl.int64) * stride
        m = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK_N,), tl.float32)
        for j0 in range(0, ny, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            ok = j < ny
            r = tl.load(row + j, mask=ok, other=0.0).to(tl.float32)
            z = (r + tl.load(g + j, mask=ok, other=0.0)) * inv_eps \
                + tl.load(logb + j, mask=ok, other=float("-inf"))
            m_new = tl.maximum(m, z)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            s = s * tl.exp(m - m_safe) + tl.exp(z - m_safe)
            m = m_new
        mx = tl.max(m, 0)
        tl.store(out + i, mx + tl.log(tl.sum(s * tl.exp(m - mx), 0)))

    @triton.jit
    def _col_lse(R, f, loga, m_out, s_out, nx, ny, stride, rows_per_split,
                 inv_eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        # The same down the columns, over one split of the rows; returns
        # the running maximum and the sum of exp(z - maximum).
        j = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        okj = j < ny
        m = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK_N,), tl.float32)
        i_lo = tl.program_id(1) * rows_per_split
        i_hi = tl.minimum(i_lo + rows_per_split, nx)
        for i0 in range(i_lo, i_hi, BLOCK_M):
            i = i0 + tl.arange(0, BLOCK_M)
            oki = i < i_hi
            r = tl.load(R + i.to(tl.int64)[:, None] * stride + j[None, :],
                        mask=oki[:, None] & okj[None, :],
                        other=0.0).to(tl.float32)
            z = (r + tl.load(f + i, mask=oki, other=0.0)[:, None]) \
                * inv_eps \
                + tl.load(loga + i, mask=oki, other=float("-inf"))[:, None]
            m_new = tl.maximum(m, tl.max(z, 0))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            s = s * tl.exp(m - m_safe) \
                + tl.sum(tl.exp(z - m_safe[None, :]), 0)
            m = m_new
        tl.store(m_out + tl.program_id(1) * ny + j, m, mask=okj)
        tl.store(s_out + tl.program_id(1) * ny + j, s, mask=okj)


def _lse(R, w, logw, inv_eps, dim):
    # log sum exp((R + w) * inv_eps + logw) along dim (w, logw run along
    # the other dimension); one read of R with Triton, else in blocks.
    nx, ny = R.shape
    if triton is not None and dim == 1:
        out = torch.empty(nx, device=R.device)
        _row_lse[(nx,)](R, w, logw, out, ny, R.stride(0), inv_eps,
                        BLOCK_N=1024, num_warps=4)
        return out
    if triton is not None:
        split, bn = 32, 64
        m = torch.empty((split, ny), device=R.device)
        s = torch.empty((split, ny), device=R.device)
        _col_lse[(-(-ny // bn), split)](R, w, logw, m, s, nx, ny,
                                        R.stride(0), -(-nx // split),
                                        inv_eps, BLOCK_M=32, BLOCK_N=bn,
                                        num_warps=4)
        mx = m.max(0).values
        mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
        return mx + torch.log((s * torch.exp(m - mx)).sum(0))
    step = 4096
    if dim == 1:
        return torch.cat([torch.logsumexp(
            (R[i:i + step].float() + w[None]) * inv_eps + logw[None], 1)
            for i in range(0, nx, step)])
    m = torch.full((ny,), -np.inf, device=R.device)
    s = torch.zeros(ny, device=R.device)
    for i in range(0, nx, step):
        z = (R[i:i + step].float() + w[i:i + step, None]) * inv_eps \
            + logw[i:i + step, None]
        m_new = torch.maximum(m, z.max(0).values)
        s = s * torch.exp(m - m_new) + torch.exp(z - m_new[None]).sum(0)
        m = m_new
    return m + torch.log(s)


def _sinkhorn_prices(X, Y, a, b, chunk, schedule=_SINKHORN):
    # Approximate OT prices u, v (u_i + v_j <= 1 - r_ij nearly
    # everywhere, with equality on nearly all pairs of the optimum): the
    # duals of entropic OT, by Sinkhorn's iterations in the log domain
    # over a decreasing epsilon, on the r matrix held on the GPU
    # (float32, or float16 if only that fits). None without a GPU or
    # room for it.
    nx, ny, n = X.m, Y.m, X.n
    if Y.device.type != "cuda":
        return None
    free = 0.8 * (torch.cuda.mem_get_info(Y.device)[0] - 2 ** 30)
    dtype = (torch.float32 if 4 * nx * ny <= free else
             torch.float16 if 2 * nx * ny <= free else None)
    if dtype is None:
        return None
    R = None
    try:
        R = torch.empty((nx, ny), dtype=dtype, device=Y.device)
        for s in range(0, nx, chunk):
            R[s:s + chunk] = (X.block(s, s + chunk) @ Y.z32.T).div_(n)
        loga = torch.log(torch.as_tensor(a, dtype=torch.float32,
                                         device=R.device))
        logb = torch.log(torch.as_tensor(b, dtype=torch.float32,
                                         device=R.device))
        u = torch.zeros(nx, device=R.device)
        v = torch.zeros(ny, device=R.device)
        for eps, iters in schedule:
            for _ in range(iters):
                # u_i = -eps log sum_j b_j exp((r_ij + v_j - 1) / eps),
                # and the same for v_j over i
                u = -eps * _lse(R, v - 1.0, logb, 1.0 / eps, 1)
                v = -eps * _lse(R, u - 1.0, loga, 1.0 / eps, 0)
        return u, v
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        R = None
        torch.cuda.empty_cache()


class _RestrictedLP:
    # Transport LP over a growing list of pairs. With scipy's bundled
    # HiGHS binding (scipy >= 1.15) new pairs are added to the live
    # model, so the simplex restarts from the last basis; otherwise each
    # round is solved from scratch with linprog (same result, slower).

    def __init__(self, nx, ny, b):
        self.nx, self.ny, self.b = nx, ny, b
        self.rows = np.zeros(0, dtype=np.int64)
        self.cols = np.zeros(0, dtype=np.int64)
        self.cost = np.zeros(0)
        self.h = None
        if _Highs is not None:
            h = _Highs()
            for name, value in [("output_flag", False),
                                ("presolve", "off"),
                                ("solver", "simplex"),
                                ("dual_feasibility_tolerance", 1e-10),
                                ("primal_feasibility_tolerance", 1e-3)]:
                h.setOptionValue(name, value)
            lp = HighsLp()
            lp.num_row_ = len(b)
            lp.row_lower_ = b
            lp.row_upper_ = b
            lp.a_matrix_.format_ = MatrixFormat.kColwise
            lp.a_matrix_.num_row_ = len(b)
            lp.a_matrix_.start_ = np.zeros(1, dtype=np.int32)
            h.passModel(lp)
            self.h = h

    def keys(self):
        return self.rows * self.ny + self.cols

    def add(self, rows, cols, cost):
        m = len(rows)
        if self.h is not None:
            index = np.empty(2 * m, dtype=np.int32)
            index[0::2] = rows
            index[1::2] = self.nx + cols
            self.h.addCols(m, cost, np.zeros(m), np.full(m, kHighsInf),
                           2 * m, 2 * np.arange(m, dtype=np.int32), index,
                           np.ones(2 * m))
        self.rows = np.concatenate([self.rows, rows])
        self.cols = np.concatenate([self.cols, cols])
        self.cost = np.concatenate([self.cost, cost])

    def start_basis(self, weight):
        # Starts the simplex from the spanning tree of listed pairs with
        # the largest total weight (a basis of the transport LP: its
        # pairs and the last row). Any basis gives the same optimum; one
        # close to it leaves few pivots.
        if self.h is None:
            return
        nx, m = self.nx, len(self.rows)
        w = weight.max() - weight + 1.0  # positive; 0 means "no edge"
        tree = minimum_spanning_tree(sp.csr_matrix(
            (w, (self.rows, nx + self.cols)), shape=(nx + self.ny,) * 2))
        tree = tree.tocoo()
        if tree.nnz != nx + self.ny - 1:
            return  # listed pairs do not connect all units
        i = np.minimum(tree.row, tree.col)
        j = np.maximum(tree.row, tree.col) - nx
        keys = self.keys()
        order = np.argsort(keys)
        basic = np.zeros(m, dtype=bool)
        basic[order[np.searchsorted(keys[order], i * self.ny + j)]] = True
        basis = HighsBasis()
        basis.col_status = np.where(basic, HighsBasisStatus.kBasic,
                                    HighsBasisStatus.kLower).tolist()
        row = [HighsBasisStatus.kLower] * len(self.b)
        row[-1] = HighsBasisStatus.kBasic
        basis.row_status = row
        basis.valid = True
        basis.alien = False
        self.h.setBasis(basis)

    def solve(self):
        # Returns the flows and the duals (u of sources, v of targets).
        if self.h is not None:
            self.h.run()
            status = self.h.getModelStatus()
            if status != HighsModelStatus.kOptimal:
                raise RuntimeError("Soft matching LP failed: "
                                   f"{self.h.modelStatusToString(status)}")
            sol = self.h.getSolution()
            x, y = np.asarray(sol.col_value), np.asarray(sol.row_dual)
        else:
            m = len(self.rows)
            A = sp.vstack([
                sp.csr_matrix((np.ones(m), (self.rows, np.arange(m))),
                              shape=(self.nx, m)),
                sp.csr_matrix((np.ones(m), (self.cols, np.arange(m))),
                              shape=(self.ny, m)),
            ]).tocsr()
            # HiGHS presolve is slow on transport LPs; dual simplex
            # alone is fast and returns a basic solution.
            res = linprog(self.cost, A_eq=A, b_eq=self.b, bounds=(0, None),
                          method="highs-ds",
                          options={"presolve": False,
                                   "dual_feasibility_tolerance": 1e-10,
                                   "primal_feasibility_tolerance": 1e-3})
            if res.status != 0:
                raise RuntimeError(f"Soft matching LP failed: {res.message}")
            x, y = res.x, res.eqlin.marginals
        return x, y[:self.nx].copy(), y[self.nx:].copy()


def _new_pairs(X, Y, u, v, keys, k_add, tol, chunk, max_keys=50_000_000):
    # Unlisted pairs with negative reduced cost 1 - r - u - v < -tol,
    # i.e. r + u + v > 1 + tol. A single-precision pass proposes each
    # row's and each column's k_add largest, and double precision
    # confirms them. When it finds none, a second single-precision pass
    # collects every pair within `margin` of the threshold, where margin
    # bounds that pass's rounding error, and double precision decides
    # them; an empty result is the optimality certificate. (A dot
    # product of n terms in float32, summed in any order, is off by at
    # most about (n + 2) * 2^-24 * |x| |y|, and |x| |y| = n for
    # z-scores; the division by n and the sums with u and v add a few
    # 2^-24 * (1 + |u| + |v|); margin is twice that.) If too many pairs
    # are that close, one double-precision pass over all pairs decides
    # instead.
    ny = Y.m
    ut = torch.from_numpy(u).to(Y.device)
    vt = torch.from_numpy(v).to(Y.device)
    new, _ = _top_pairs(X, Y, ut.float(), vt.float(), k_add, k_add,
                        1.0 + tol, chunk)
    new = new[~np.isin(new, keys)]
    if len(new):
        rows, cols = new // ny, new % ny
        s = _pair_r(X, Y, rows, cols) + u[rows] + v[cols]
        new = new[s > 1.0 + tol]
        if len(new):
            return new, None
    margin = 2 * _U32 * (X.n + 8
                         + 4 * (1 + np.abs(u).max() + np.abs(v).max()))
    near, count = _top_pairs(X, Y, ut.float(), vt.float(), 0, 0,
                             1.0 + tol - margin, chunk, max_keys=max_keys)
    if near is None:
        new, count = _top_pairs(X, Y, ut, vt, k_add, k_add, 1.0 + tol,
                                chunk, double=True)
        return new[~np.isin(new, keys)], count
    near = near[~np.isin(near, keys)]
    rows, cols = near // ny, near % ny
    s = _pair_r(X, Y, rows, cols) + u[rows] + v[cols]
    return near[s > 1.0 + tol], count


def exact_plan_shortlist(Zx, Zy, count_x, count_y, init_keys=None,
                         k_source=5, k_target_extra=5, k_add=5, tol=1e-9,
                         max_rounds=1000, device=None, verbose=False):
    # Exact OT plan between the units (rows) of Zx and Zy (z-scores,
    # units x images, cost 1 - Pearson r) with masses proportional to
    # the integer counts, as a sparse matrix; same optimum as ot.emd on
    # the dense cost matrix. init_keys (pairs i * ny + j, e.g. the
    # previous fold's plan) are added to the starting short list.
    #
    # Shortlist method (Gottschlich & Schuhmacher 2014): solve the LP on
    # a short list of candidate pairs, then check every pair's reduced
    # cost with the LP duals. If none is negative the plan is optimal
    # for the full problem; otherwise add the most negative pairs of
    # each row and column and solve again.
    #
    # In units of 1 / (NX * NY), with NX and NY the summed counts, the
    # supplies are count_x * NY and the demands count_y * NX, all
    # integers. Integer marginals make the LP degenerate (many optimal
    # duals), and a restricted LP may return duals that flag pairs which
    # cannot improve the plan. The classic perturbation of the marginals
    # (Charnes) removes this: supplies + eps, last demand + nx * eps.
    # With eps = 1 / (4 nx) every basis is non-degenerate, each flow
    # moves by at most 1/4, and flows of the unperturbed optimum are
    # integers, so rounding the perturbed optimum gives the exact
    # unperturbed one; the duals certify it because reduced costs do not
    # depend on the marginals. The LP is solved in units of eps, where
    # all marginals and flows are integers (eps-sized flows are below
    # HiGHS's precision otherwise).
    #
    # The starting short list holds each unit's best pairs under
    # approximate OT prices (Sinkhorn, on the GPU), which contain nearly
    # all pairs of the optimum, so few and short rounds follow; without
    # a GPU, or room on it for the r matrix, the pairs with the highest
    # r.
    #
    # Source units that do not fit on the GPU next to the target units
    # stay in host memory and are streamed; single-precision passes run
    # without TF32 (their error bound above assumes true float32).
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device.type, enabled=False):
            try:
                return _solve(Zx, Zy, count_x, count_y, init_keys, k_source,
                              k_target_extra, k_add, tol, max_rounds, device,
                              verbose)
            except torch.cuda.OutOfMemoryError:
                pass
            # e.g. another process took GPU memory: start again with the
            # source units in host memory, and if that fails too, on the
            # CPU (same result). Outside the except block, so the failed
            # attempt's tensors are freed first.
            torch.cuda.empty_cache()
            print("    GPU out of memory; solving again with source units "
                  "in host memory", flush=True)
            try:
                return _solve(Zx, Zy, count_x, count_y, init_keys, k_source,
                              k_target_extra, k_add, tol, max_rounds, device,
                              verbose, host=True)
            except torch.cuda.OutOfMemoryError:
                pass
            torch.cuda.empty_cache()
            print("    GPU out of memory again; solving on the CPU",
                  flush=True)
            return _solve(Zx, Zy, count_x, count_y, init_keys, k_source,
                          k_target_extra, k_add, tol, max_rounds,
                          torch.device("cpu"), verbose)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _solve(Zx, Zy, count_x, count_y, init_keys, k_source, k_target_extra,
           k_add, tol, max_rounds, device, verbose, host=False):
    nx, ny, n = Zx.shape[0], Zy.shape[0], Zx.shape[1]
    NX, NY = int(count_x.sum()), int(count_y.sum())
    chunk = max(1024, min(2 ** 27 // ny, 2 ** 27 // n))
    Y = _Units(Zy, device)
    budget = np.inf
    if device.type == "cuda":
        torch.cuda.empty_cache()
        budget = 0.0 if host else 0.7 * torch.cuda.mem_get_info(device)[0] \
            - 12 * chunk * ny - 2 ** 30
    X = _Units(Zx, device, budget)
    t0 = time.time()

    supply = 4 * nx * NY * count_x.astype(np.int64) + 1
    demand = 4 * nx * NX * count_y.astype(np.int64)
    demand[-1] += nx
    rows, cols = _north_west_corner(supply, demand)
    # The short list is only a starting guess (the check below makes
    # the result exact), so single precision is enough here.
    prices = _sinkhorn_prices(X, Y, count_x / NX, count_y / NY, chunk)
    t_prices = time.time() - t0
    if prices is not None:
        u, v = prices
        k_row = int(np.ceil(ny / nx)) + 2
        k_col = int(np.ceil(nx / ny)) + 4
    else:
        u = torch.zeros(nx, dtype=torch.float32, device=device)
        v = torch.zeros(ny, dtype=torch.float32, device=device)
        k_row = k_source
        k_col = 2 * int(np.ceil(nx / ny)) + k_target_extra
    start, _ = _top_pairs(X, Y, u, v, k_row, k_col, -np.inf, chunk)
    keys = np.union1d(rows * ny + cols, start)
    if init_keys is not None:
        keys = np.union1d(keys, init_keys)
    lp = _RestrictedLP(nx, ny, np.concatenate([supply, demand]).astype(
        np.float64))
    rows, cols = keys // ny, keys % ny
    cost = 1.0 - _pair_r(X, Y, rows, cols)
    lp.add(rows, cols, cost)
    t_basis = None
    if prices is not None and nx >= 10 * ny:
        # Simplex start: the tree of pairs carrying the most mass in the
        # entropic plan, a_i b_j exp((u_i + v_j - cost_ij) / epsilon).
        # Close to the optimum when each source unit goes mostly to one
        # target (many more source units); with similar counts the
        # default start is faster.
        t1 = time.time()
        eps = _SINKHORN[-1][0]
        lp.start_basis(
            (u.double().cpu().numpy()[rows] + v.double().cpu().numpy()[cols]
             - cost) / eps + np.log(count_x / NX)[rows]
            + np.log(count_y / NY)[cols])
        t_basis = time.time() - t1
    if verbose:
        where = "GPU" if X.z64.device.type == "cuda" else (
            "GPU (float32 only)" if X.z32.device.type == "cuda"
            else "host")
        how = "highest r" if prices is None else (
            f"Sinkhorn prices {t_prices:.1f}s" + (
                "" if t_basis is None else f", basis {t_basis:.1f}s"))
        print(f"    start: {len(keys)} pairs ({how}), "
              f"{time.time() - t0:.1f}s, source units on {where}",
              flush=True)

    for rnd in range(max_rounds):
        t1 = time.time()
        x, u, v = lp.solve()
        t2 = time.time()
        new, count = _new_pairs(X, Y, u, v, lp.keys(), k_add, tol, chunk)
        if verbose:
            checked = "all pairs checked" if count is not None else \
                "screened"
            print(f"    round {rnd}: {len(lp.rows)} pairs, LP "
                  f"{t2 - t1:.1f}s, check {time.time() - t2:.1f}s "
                  f"({checked}), {len(new)} added", flush=True)
        if len(new) == 0:
            flow = np.rint(x / (4 * nx))
            if not (np.all(np.bincount(lp.rows, flow, nx)
                           == count_x * NY)
                    and np.all(np.bincount(lp.cols, flow, ny)
                               == count_y * NX)):
                raise RuntimeError("Soft matching: rounded plan does "
                                   "not have the right marginals.")
            keep = flow > 0
            return sp.csr_matrix(
                (flow[keep] / (NX * NY),
                 (lp.rows[keep], lp.cols[keep])), shape=(nx, ny))
        rows, cols = new // ny, new % ny
        lp.add(rows, cols, 1.0 - _pair_r(X, Y, rows, cols))
    raise RuntimeError("Soft matching: no optimality certificate after "
                       f"{max_rounds} rounds.")


class PairwiseSoftMatchingMetric(BaseMetric):
    # pair_scores averages plain Pearson r (no Spearman-Brown form).
    score_kinds = {"pearson": "r"}

    def __init__(
        self,
        n_splits: int = 10,
        random_state: int = 42,
        solver: str = "shortlist",
        max_iter: int = 10**12,
        device: Optional[str] = None,
        verbose: bool = False,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling)
        if solver not in ("shortlist", "fast", "pot"):
            raise ValueError("solver must be 'shortlist', 'fast' or 'pot'.")
        self.n_splits = n_splits
        self.random_state = random_state
        self.solver = solver
        self.max_iter = max_iter
        self.device = device
        self.verbose = verbose

    def match(self, X: np.ndarray, Y: np.ndarray, init_keys=None):
        # Exact OT plan (n_source x n_target), cost 1 - Pearson r,
        # uniform marginals. init_keys (pairs i * n_target + j) are
        # extra starting pairs for "shortlist" and "fast". All solvers
        # give the same optimum; "pot" needs the dense cost matrix and
        # is much slower on big layers. "fast" (soft_matching_fast.py)
        # returns a plan only when it is certified to be the unique
        # optimum, else the shortlist solver runs.
        #
        # Units with the same training profile (equal up to scale and
        # offset, e.g. units silent on every training image) have the
        # same costs, so the optimum does not say how to divide mass
        # among them, yet their test responses can differ. They are
        # matched as one unit and share its plan equally. This is one of
        # the optimal plans, and it does not depend on unit order or
        # solver.
        Zx = _zscore(X, units_first=True)
        Zy = _zscore(Y, units_first=True)
        nx, ny = Zx.shape[0], Zy.shape[0]
        first_x, group_x, count_x = _tie_groups(Zx)
        first_y, group_y, count_y = _tie_groups(Zy)
        if len(first_x) < nx:
            Zx = Zx[first_x]
        if len(first_y) < ny:
            Zy = Zy[first_y]
        my = len(first_y)
        if self.solver in ("shortlist", "fast"):
            if init_keys is not None:
                init_keys = np.unique(group_x[init_keys // ny] * my
                                      + group_y[init_keys % ny])
            plan = None
            if self.solver == "fast":
                from .soft_matching_fast import exact_plan_fast
                plan = exact_plan_fast(
                    Zx, Zy, count_x, count_y, init_keys=init_keys,
                    device=self.device, verbose=self.verbose)
            if plan is None:
                plan = exact_plan_shortlist(
                    Zx, Zy, count_x, count_y, init_keys=init_keys,
                    device=self.device, verbose=self.verbose)
        else:
            cost = 1.0 - Zx @ Zy.T / Zx.shape[1]
            plan, log = ot.emd(count_x / nx, count_y / ny, cost,
                               numItermax=self.max_iter, log=True)
            if log["result_code"] != 1:
                raise RuntimeError(
                    f"Exact soft matching did not reach the optimum: "
                    f"{log['warning']}")
            plan = sp.csr_matrix(plan)
        return _expand(plan, group_x, count_x, group_y, count_y)

    def pair_scores(self, plan, X_test: np.ndarray, Y_test: np.ndarray,
                    chunk: int = 50000) -> np.ndarray:
        # score_j = sum_i P(i|j) * r_test(x_i, y_j),
        # P(i|j) = n_target * plan[i, j].
        ny = plan.shape[1]
        if sp.issparse(plan):
            plan = plan.tocoo()
            rows, cols, vals = plan.row, plan.col, plan.data
        else:
            rows, cols = np.nonzero(plan)
            vals = plan[rows, cols]
        weights = vals * ny
        Xt, Yt = _zscore(X_test), _zscore(Y_test)
        r = np.empty(len(rows))
        for s in range(0, len(rows), chunk):
            i, j = rows[s:s + chunk], cols[s:s + chunk]
            r[s:s + chunk] = np.einsum(
                "ni,ni->i", Xt[:, i], Yt[:, j]) / Xt.shape[0]
        return np.bincount(cols, weights=weights * r, minlength=ny)

    def _fold(self, X_train, Y_train, X_test, Y_test, name, init_keys=None):
        t0 = time.time()
        plan = self.match(X_train, Y_train, init_keys).tocoo()
        t1 = time.time()
        scores = self.pair_scores(plan, X_test, Y_test)
        print(f"[SoftMatchingPairwise] {name}: {X_train.shape[1]} x "
              f"{Y_train.shape[1]} units, matching {t1 - t0:.1f}s, "
              f"scoring {time.time() - t1:.1f}s", flush=True)
        return scores, plan.row.astype(np.int64) * plan.shape[1] + plan.col

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:

        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
            if test_source is not None:
                test_source = test_source.reshape(test_source.shape[0], -1)

        if test_source is not None:
            return {"pearson": self._fold(
                source, target, test_source, test_target, "test set")[0][None]}

        if stratify_on is not None:
            kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                 random_state=self.random_state)
            splits = kf.split(source, stratify_on)
        else:
            kf = KFold(n_splits=self.n_splits, shuffle=True,
                       random_state=self.random_state)
            splits = kf.split(source)

        # Folds share most training images, so each fold's start list
        # also holds the previous fold's plan; the result is the same,
        # only faster.
        scores, keys = [], None
        for k, (tr, te) in enumerate(splits):
            fold_scores, keys = self._fold(
                source[tr], target[tr], source[te], target[te],
                f"fold {k + 1}/{self.n_splits}", keys)
            scores.append(fold_scores)
        return {"pearson": np.stack(scores)}

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:

        return self._summarize(self.compute_raw(
            source, target, test_source, test_target, stratify_on
        ))

    def compute_test_sets(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_sets: Dict[str, tuple],
        ceilings: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Dict[str, Union[np.ndarray, float]]]:
        # compute() for several held-out sets that share one training
        # set. The plan depends only on the training images, so it is
        # matched once and scored on each set. test_sets maps a name to
        # (test_source, test_target); each result is what
        # compute(source, target, test_source, test_target) returns.
        # ceilings, if given, maps a name to that set's ceiling, used
        # for it in place of self.ceiling.
        source = source.reshape(source.shape[0], -1)
        t0 = time.time()
        plan = self.match(source, target).tocoo()
        t1 = time.time()
        out = {}
        for name, (test_source, test_target) in test_sets.items():
            scores = self.pair_scores(
                plan, test_source.reshape(test_source.shape[0], -1),
                test_target)
            with self._ceiling_as(None if ceilings is None
                                  else ceilings[name]):
                out[name] = self._summarize({"pearson": scores[None]})
        print(f"[SoftMatchingPairwise] {', '.join(test_sets)}: "
              f"{source.shape[1]} x {target.shape[1]} units, matching "
              f"{t1 - t0:.1f}s, scoring {time.time() - t1:.1f}s",
              flush=True)
        return out

    @contextlib.contextmanager
    def _ceiling_as(self, ceiling):
        # Score with this ceiling in place of self.ceiling (None keeps
        # self.ceiling), floored as BaseMetric floors it.
        saved = self.ceiling
        if ceiling is not None:
            self.ceiling = np.maximum(
                np.asarray(ceiling, dtype=np.float64), 1e-6)
        try:
            yield
        finally:
            self.ceiling = saved

    def _summarize(self, raw_scores):
        processed_scores = {}
        for key, value in raw_scores.items():
            ceiled_scores = self.apply_ceiling(value, key)
            ceiled_median_scores = (
                np.median(ceiled_scores, axis=1)
                if ceiled_scores.ndim > 1 else ceiled_scores
            )
            unceiled_median_scores = (
                np.median(value, axis=1)
                if value.ndim > 1 else value
            )

            processed_scores.update({
                f"raw_{key}": value,
                f"ceiled_{key}": ceiled_scores,
                f"median_unceiled_{key}": unceiled_median_scores,
                f"median_ceiled_{key}": ceiled_median_scores,
                f"final_{key}": float(np.mean(ceiled_median_scores)),
                f"final_unceiled_{key}": float(
                    np.mean(unceiled_median_scores)),
            })

        return processed_scores
