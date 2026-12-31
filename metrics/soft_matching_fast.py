"""Fast exact solver for the soft-matching plan (solver="fast").

`soft_matching_pairwise`, `soft_matching_fullsum` and their region
versions find the exact optimal-transport plan between model and brain
units with the shortlist method: an LP on a short list of pairs, a check
of every pair against the LP's duals, more pairs, repeat. This module
does the same steps faster and returns the same plan:

1. Sinkhorn prices on the GPU (the metric's own, run to a smaller
   epsilon), and a start list of about 4 (nx + ny) pairs with the lowest
   reduced cost under them, plus each unit's best pairs and the
   north-west-corner support (a feasible flow).
2. The LP on the list, solved exactly in integers on the CPU by
   `soft_matching_tcs.cpp` (cost scaling, a port of LEMON's
   CostScaling). Costs are 1 - r rounded to integers times 2^-bits;
   supplies and demands are the metric's integer masses. The flow and
   potentials pass an integer optimality check on the list.
3. The metric's check of every pair against those duals (its float32
   pass with its error margin, float64 for the pairs near the
   threshold). Violating pairs are added and the LP restarts from its
   last flow, until none violates.
4. An exact certificate that the plan is the unique optimum of the
   metric's LP (float64 costs taken as exact numbers; cycle gap in
   Python integers, see _cycle_gap).

The plan is returned only with that certificate. A unique optimum is
the plan every exact solver finds, so the result is the shortlist
solver's plan, bit for bit. In every other case exact_plan_fast returns
None and the metric runs the shortlist solver: no CUDA device, no C++
compiler, the r matrix does not fit on the GPU, out of memory, too many
pairs near the threshold, or an optimum that is not unique (ties).

Build. The library is built on first use, with `$CXX` (default g++),
and cached in `$BBS_TCS_CACHE` (default ~/.cache/bbscore) under a name
that changes with the source. To build it by hand:

    g++ -O3 -std=c++17 -shared -fPIC metrics/soft_matching_tcs.cpp \\
        -o libtcs.so

and set BBS_TCS_LIB=/path/to/libtcs.so. Do not add -march=native when
the library is shared between machines with different CPUs.

Run. The solver is a parameter of the soft-matching metrics:

    python run.py --model M --layer L --benchmark B \\
        --metric soft_matching_fullsum --metric-params '{"solver": "fast"}'

The same works for soft_matching_pairwise, soft_matching_regions and
soft_matching_fullsum_regions. From Python:

    PairwiseSoftMatchingMetric(solver="fast")
    FullSumSoftMatchingMetric(solver="fast")

With verbose=True the metric prints each round of the fast solver.
"""
import collections
import ctypes
import hashlib
import os
import subprocess
import tempfile
import threading
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import breadth_first_order, connected_components

from . import soft_matching_pairwise as S

_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "soft_matching_tcs.cpp")
_ALPHA = 16  # cost-scaling factor (LEMON's default)
_MULT = 4  # start list size, in units of nx + ny pairs
_EPS0 = 3e-5  # first epsilon of cost scaling, from the Sinkhorn prices
# The metric's Sinkhorn schedule, on to epsilon 0.001: the pairs of the
# optimum then sit among the few (nx + ny) pairs of lowest reduced cost.
_SCHEDULE = S._SINKHORN + ((0.002, 50), (0.001, 50))

_lib = None
_lib_error = None
_lib_lock = threading.Lock()


class _Fallback(Exception):
    # The fast solver cannot give a certified plan; the shortlist
    # solver runs instead.
    pass


def _library_path():
    path = os.environ.get("BBS_TCS_LIB")
    if path:
        return path
    with open(_SOURCE, "rb") as f:
        tag = hashlib.md5(f.read()).hexdigest()[:12]
    cache = os.environ.get("BBS_TCS_CACHE", os.path.join(
        os.path.expanduser("~"), ".cache", "bbscore"))
    path = os.path.join(cache, f"libtcs_{tag}.so")
    if os.path.exists(path):
        return path
    os.makedirs(cache, exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
    os.close(fd)
    try:
        out = subprocess.run([cxx, "-O3", "-std=c++17", "-shared", "-fPIC",
                              _SOURCE, "-o", tmp],
                             capture_output=True, text=True)
        if out.returncode:
            raise OSError(f"building {_SOURCE} with {cxx} failed: "
                          f"{out.stderr.strip()[-2000:]}")
        # Atomic, so processes building at the same time do not clash.
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _load_library():
    # Built and loaded once per process; a failure is remembered.
    global _lib, _lib_error
    with _lib_lock:
        if _lib is None and _lib_error is None:
            try:
                lib = ctypes.CDLL(_library_path())
                i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
                i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
                f64 = np.ctypeslib.ndpointer(np.float64,
                                             flags="C_CONTIGUOUS")
                vp, c_int, c_dbl = ctypes.c_void_p, ctypes.c_int, \
                    ctypes.c_double
                for name, res, args in (
                        ("tcs_new", vp, [c_int, c_int, i64, i64, c_int,
                                         c_int]),
                        ("tcs_free", None, [vp]),
                        ("tcs_add", None, [vp, ctypes.c_int64, i32, i32,
                                           i64]),
                        ("tcs_run", c_dbl, [vp, c_dbl]),
                        ("tcs_restart", c_dbl, [vp, c_dbl, c_dbl]),
                        ("tcs_get_flow", None, [vp, i64]),
                        ("tcs_get_pot", c_int, [vp, i64]),
                        ("tcs_set_lazy", None, [vp, c_int]),
                        ("tcs_set_tree_exit", None, [vp, c_int]),
                        ("tcs_set_prices", None, [vp, f64, f64, c_dbl]),
                        ("tcs_phases", c_int, [vp])):
                    f = getattr(lib, name)
                    f.restype, f.argtypes = res, args
                _lib = lib
            except (OSError, AttributeError) as e:
                _lib_error = f"no solver library ({e})"
        if _lib is None:
            raise _Fallback(_lib_error)
        return _lib


def _cost_bits(nx, ny):
    # Costs are integers times 2^-bits. The solver's internal costs,
    # cost * (n + 1) * alpha, and its potentials must fit in int64.
    return int(np.floor(61.0 - np.log2(2.0 * (nx + ny + 1) * _ALPHA)))


def _icost(cost, bits):
    return np.rint(np.ldexp(cost, bits)).astype(np.int64)


class _ListLP:
    # The transport LP on a list of pairs, kept in the library between
    # rounds: a later round adds pairs to the solved problem and
    # restarts cost scaling from its flow and potentials. Each solve
    # ends with an integer certificate on the listed pairs (exact
    # marginals, reduced cost >= 0 on every pair, = 0 where flow > 0).

    def __init__(self, lib, nx, ny, sup, dem, bits, u0, v0):
        self.lib, self.nx, self.ny, self.bits = lib, nx, ny, bits
        self.sup, self.dem = sup, dem
        self.h = lib.tcs_new(nx, ny, sup, dem, _ALPHA, bits)
        lib.tcs_set_lazy(self.h, 1)
        lib.tcs_set_tree_exit(self.h, 1)
        lib.tcs_set_prices(self.h, np.ascontiguousarray(u0, np.float64),
                           np.ascontiguousarray(v0, np.float64), _EPS0)
        self.rows, self.cols, self.icost = [], [], []
        self.rounds = 0

    def add(self, rows, cols, icost):
        rows = np.ascontiguousarray(rows, np.int32)
        cols = np.ascontiguousarray(cols, np.int32)
        icost = np.ascontiguousarray(icost, np.int64)
        self.lib.tcs_add(self.h, len(rows), rows, cols, icost)
        self.rows.append(rows)
        self.cols.append(cols)
        self.icost.append(icost)

    def solve(self):
        # Flows (in the order the pairs were added) and duals u, v in
        # cost units, cost - u_i - v_j >= 0 on every listed pair.
        if self.rounds:
            self.lib.tcs_restart(self.h, 0.0, 1.0)
        status = self.lib.tcs_run(self.h, 0.0)
        if status != 0.0:
            raise _Fallback(f"LP solver failed (status {status:g})")
        self.rounds += 1
        nx, ny = self.nx, self.ny
        rows, cols = np.concatenate(self.rows), np.concatenate(self.cols)
        icost = np.concatenate(self.icost)
        flow = np.empty(len(rows), np.int64)
        pot = np.empty(nx + ny, np.int64)
        self.lib.tcs_get_flow(self.h, flow)
        if not self.lib.tcs_get_pot(self.h, pot):
            raise _Fallback("LP solver returned no potentials")
        rc = icost + pot[rows] - pot[nx + cols.astype(np.int64)]
        if not (np.all(flow >= 0)
                and np.array_equal(np.bincount(rows, flow, nx),
                                   self.sup.astype(np.float64))
                and np.array_equal(np.bincount(cols, flow, ny),
                                   self.dem.astype(np.float64))
                and np.all(rc >= 0) and np.all(rc[flow > 0] == 0)):
            raise _Fallback("LP solution failed its integer check")
        u = -pot[:nx] * 2.0 ** -self.bits
        v = pot[nx:] * 2.0 ** -self.bits
        c = 0.5 * (u.max() + u.min())
        return flow, u - c, v + c

    def free(self):
        if self.h:
            self.lib.tcs_free(self.h)
            self.h = None

    def __del__(self):
        self.free()


def _start_list(X, Y, u, v, target, k_row, k_col, extra, chunk, lo=0.9,
                hi=1.1, bins=200_000):
    # Keys i * ny + j of: every pair with s = r + u + v >= thr, thr set
    # so that about `target` pairs pass; each row's k_row and each
    # column's k_col largest s; and `extra`. Two passes over all pairs.
    nx, ny = X.m, Y.m
    k_row, k_col = min(k_row, ny), min(k_col, nx)
    hist = torch.zeros(bins, dtype=torch.float64, device=Y.device)
    above = 0
    for s in range(0, nx, chunk):
        Sc = X.block(s, s + chunk) @ Y.z32.T / X.n \
            + u[s:s + chunk, None] + v[None]
        above += int((Sc >= hi).sum())
        hist += torch.histc(Sc, bins=bins, min=lo, max=hi).double()
    # pairs with s >= each bin's lower edge
    count = above + np.cumsum(hist.cpu().numpy()[::-1])[::-1]
    edges = lo + (hi - lo) * np.arange(bins) / bins
    ok = np.nonzero(count >= target)[0]
    thr = float(edges[ok[-1]]) if len(ok) else lo
    keys = [np.asarray(extra, np.int64)]
    best_s = torch.full((0, ny), -np.inf, device=Y.device)
    best_i = torch.zeros((0, ny), dtype=torch.int64, device=Y.device)
    for s in range(0, nx, chunk):
        Sc = X.block(s, s + chunk) @ Y.z32.T / X.n \
            + u[s:s + chunk, None] + v[None]
        i, j = (Sc >= thr).nonzero(as_tuple=True)
        keys.append(((i + s) * ny + j).cpu().numpy())
        _, j = torch.topk(Sc, k_row, dim=1)
        i = torch.arange(s, s + Sc.shape[0], device=Y.device)[:, None]
        keys.append((i * ny + j).reshape(-1).cpu().numpy())
        val, i = torch.topk(Sc, min(k_col, Sc.shape[0]), dim=0)
        best_s = torch.cat([best_s, val])
        best_i = torch.cat([best_i, i + s])
        if best_s.shape[0] > k_col:
            best_s, keep = torch.topk(best_s, k_col, dim=0)
            best_i = torch.gather(best_i, 0, keep)
        del Sc
    j = torch.arange(ny, device=Y.device)[None]
    keys.append((best_i * ny + j).reshape(-1).cpu().numpy())
    return np.unique(np.concatenate(keys))


def _check(X, Y, u, v, keys, tol, chunk):
    # The metric's final check (_new_pairs): every pair within its
    # float32 error margin of r + u + v > 1 + tol, decided in float64.
    # Returns the unlisted pairs kept (keys sorted), their costs, which
    # violate, and a lower bound on the reduced cost of all other
    # unlisted pairs (the margin is twice the float32 error bound).
    ny = Y.m
    ut = torch.from_numpy(u).to(Y.device)
    vt = torch.from_numpy(v).to(Y.device)
    margin = 2 * S._U32 * (X.n + 8
                           + 4 * (1 + np.abs(u).max() + np.abs(v).max()))
    near, _ = S._top_pairs(X, Y, ut.float(), vt.float(), 0, 0,
                           1.0 + tol - margin, chunk, max_keys=50_000_000)
    if near is None:
        raise _Fallback("too many pairs near the threshold")
    k = np.searchsorted(keys, near)
    k[k == len(keys)] = 0
    near = near[keys[k] != near]
    rows, cols = near // ny, near % ny
    r = S._pair_r(X, Y, rows, cols)
    viol = r + u[rows] + v[cols] > 1.0 + tol
    return near, 1.0 - r, viol, margin / 2 - tol - 1e-12


def _k_needed(*arrays):
    # The K with every value an integer times 2^-K.
    k = 0
    for a in arrays:
        a = np.asarray(a, np.float64)
        a = a[a != 0]
        if len(a):
            _, e = np.frexp(a)
            k = max(k, int((53 - e).max()))
    if k > 1000:
        raise _Fallback("values too small for the exact certificate")
    return k


def _exact(x, K):
    # float64 values -> Python ints x * 2^K (exact for K from _k_needed)
    y = np.ldexp(np.asarray(x, np.float64), K)
    if not np.all(y == np.rint(y)):
        raise _Fallback("K too small for an exact integer")
    return [int(t) for t in y.tolist()]


def _cycle_sign(m, arcs):
    # Sign of the minimum cycle weight of a digraph on nodes 0..m-1;
    # arcs: {(a, b): w}, a != b, w Python ints (exact). Returns
    # (status, lb, P): "neg" (a cycle of weight < 0), "zero" (none
    # negative, one of weight 0; lb 0) or "pos" (every cycle > 0; lb a
    # lower bound on the minimum cycle weight, None without cycles). P:
    # potentials with w + P_a - P_b >= 0 on every arc.
    # Bellman-Ford with a queue from a virtual source joined to every
    # node at weight 0. cnt[b] counts the arcs of the walk whose weight
    # d[b] holds; d only decreases, so a walk of >= m arcs repeats a node
    # with a lower d, and the arcs between weigh < 0.
    adj = [[] for _ in range(m)]
    for (a, b), w in arcs.items():
        adj[a].append((b, w))
    d, cnt = [0] * m, [0] * m
    inq = [True] * m
    q = collections.deque(range(m))
    while q:
        a = q.popleft()
        inq[a] = False
        da, ca = d[a], cnt[a] + 1
        for b, w in adj[a]:
            if da + w < d[b]:
                d[b] = da + w
                cnt[b] = ca
                if ca >= m:
                    return "neg", None, None
                if not inq[b]:
                    inq[b] = True
                    q.append(b)
    keys = list(arcs)
    red = [w + d[a] - d[b] for (a, b), w in arcs.items()]
    if min(red) < 0:
        raise _Fallback("cycle check failed")
    ia = np.array([a for a, _ in keys], np.int64)
    ib = np.array([b for _, b in keys], np.int64)
    zero = np.array([r == 0 for r in red])
    gz = sp.csr_matrix((np.ones(int(zero.sum())), (ia[zero], ib[zero])),
                       shape=(m, m))
    nz, _ = connected_components(gz, directed=True, connection="strong")
    if nz < m:  # >= 2 nodes strongly connected by 0-arcs: a 0-cycle
        return "zero", 0, d
    ga = sp.csr_matrix((np.ones(len(keys)), (ia, ib)), shape=(m, m))
    na, la = connected_components(ga, directed=True, connection="strong")
    if na == m:  # acyclic
        return "pos", None, d
    inside = (la[ia] == la[ib]).tolist()
    # a cycle lies in one component and has an arc > 0
    return "pos", min(r for r, x in zip(red, inside) if x and r > 0), d


def _cycle_gap(nx, ny, prow, pcol, pc, arow, acol, ac, arc_float,
               rest_float, u, v, tau=1e-6, fw_max=300):
    # Exact certificate that a plan is the unique optimum of the
    # metric's LP: minimise sum c_ij x_ij over plans with the given
    # marginals, with c_ij = 1 - r_ij the float64 costs, taken as exact
    # numbers.
    #
    # prow, pcol, pc: the plan's pairs (flow > 0) and their costs.
    # arow, acol, ac, arc_float: every other pair that may be near
    # tight (listed pairs without flow and the unlisted pairs the check
    # kept), their costs and float reduced costs c - u - v. rest_float:
    # a lower bound on c - u - v of every pair not passed. u, v: the
    # LP's float64 duals. Returns (unique, gap): gap is the exact cycle
    # gap below, or a lower bound on it.
    #
    # The plan is the unique optimum iff every move away from it costs
    # more. Moves are circulations that split into alternating cycles:
    # more flow on any pair (row -> column), less on a plan pair
    # (column -> row). With exact duals U, V that make the plan's pairs
    # tight, a cycle costs the sum of the reduced costs c - U - V of its
    # non-plan pairs. The plan's support is a forest (else it holds a
    # cycle of cost 0); each tree is contracted to one node. The cycle
    # gap G is the minimum weight of a cycle in the contracted graph
    # (non-plan pairs as arcs, reduced costs as weights; a pair inside
    # one tree is a self-loop), and the plan is the unique optimum iff
    # G > 0.
    #
    # Costs and duals are float64, i.e. integers times 2^-K for one K;
    # the tree duals and the reduced costs of the pairs with float
    # reduced cost <= tau are computed in Python integers, so G is
    # exact (Floyd-Warshall up to fw_max contracted nodes; above that
    # only its sign, by _cycle_sign). Pairs above tau are not evaluated
    # exactly: their exact reduced cost is at least the float value -
    # 2 * drift - rounding, with drift the largest |U - u|, |V - v|. A
    # simple cycle through one of them costs at least that plus (trees -
    # 1) times the most negative contracted arc (bound_rest; or, with
    # the potentials of _cycle_sign, that minus their spread). The plan
    # is certified when G > 0 and bound_rest > 0.
    nn = nx + ny
    prow = np.asarray(prow, np.int64)
    pcol = np.asarray(pcol, np.int64)
    g = sp.coo_matrix((np.ones(len(prow)), (prow, nx + pcol)),
                      shape=(nn, nn)).tocsr()
    g = (g + g.T).tocsr()
    ncomp, comp = connected_components(g, directed=False)
    if len(prow) != nn - ncomp:  # the plan's support has a cycle
        return False, 0.0
    sel = np.nonzero(np.asarray(arc_float) <= tau)[0]
    ar = np.asarray(arow)[sel].astype(np.int64)
    acc = np.asarray(acol)[sel].astype(np.int64)
    acost = np.asarray(ac, np.float64)[sel]
    uv = np.concatenate([np.asarray(u, np.float64),
                         np.asarray(v, np.float64)])
    K = _k_needed(pc, acost, uv)
    scale = 2.0 ** -K

    # Exact tree duals D (rows i, columns as nodes nx + j) with
    # D_i + D_nx+j = C_ij on plan pairs: one BFS from a virtual node
    # joined to one node of every tree, which takes its float dual.
    first = np.full(ncomp, -1, np.int64)
    first[comp[::-1]] = np.arange(nn)[::-1]
    root = sp.csr_matrix((np.ones(ncomp), (first, np.zeros(ncomp, np.int64))),
                         shape=(nn, 1))
    gv = sp.bmat([[g, root], [None, sp.csr_matrix((1, 1))]]).tocsr()
    gv = (gv + gv.T).tocsr()
    order, pred = breadth_first_order(gv, nn, directed=False,
                                      return_predecessors=True)
    pair_cost = dict(zip(zip(prow.tolist(), pcol.tolist()), _exact(pc, K)))
    uv_exact = _exact(uv, K)
    D = [None] * nn
    for w in order[1:].tolist():
        p = int(pred[w])
        if p == nn:
            D[w] = uv_exact[w]
        elif w < nx:  # row w, parent column p
            D[w] = pair_cost[(w, p - nx)] - D[p]
        else:  # column w, parent row p
            D[w] = pair_cost[(p, w - nx)] - D[p]
    # float(int) is correctly rounded, and * 2^-K is exact
    Df = np.array([float(x) for x in D]) * scale
    drift = float(np.abs(Df - uv).max()) + 2.0 ** -52 * float(
        np.abs(uv).max())

    # exact reduced costs of the near-tight pairs; the contracted graph
    C_a = _exact(acost, K)
    ca, cb = comp[ar].tolist(), comp[nx + acc].tolist()
    best_self, cross = None, {}
    for t, (i, j) in enumerate(zip(ar.tolist(), acc.tolist())):
        w = C_a[t] - D[i] - D[nx + j]
        a, b = ca[t], cb[t]
        if a == b:
            if best_self is None or w < best_self:
                best_self = w
        elif (a, b) not in cross or w < cross[(a, b)]:
            cross[(a, b)] = w
    best_cross, status, spread = None, None, None
    if cross:
        nodes = sorted({x for e in cross for x in e})
        idx = {x: q for q, x in enumerate(nodes)}
        m = len(nodes)
    if cross and m > fw_max:
        status, lb, P = _cycle_sign(
            m, {(idx[a], idx[b]): w for (a, b), w in cross.items()})
        if status != "neg":
            best_cross = lb
            spread = max(P + [0]) - min(P + [0])
    elif cross:
        # minimum cycle through the trees (Floyd-Warshall, exact)
        dist = [[None] * m for _ in range(m)]
        for (a, b), w in cross.items():
            dist[idx[a]][idx[b]] = w
        for k in range(m):
            dk = dist[k]
            for i in range(m):
                dik = dist[i][k]
                if dik is None:
                    continue
                di = dist[i]
                for j in range(m):
                    if dk[j] is not None and (di[j] is None
                                              or dik + dk[j] < di[j]):
                        di[j] = dik + dk[j]
        diag = [dist[i][i] for i in range(m) if dist[i][i] is not None]
        best_cross = min(diag) if diag else None
    cands = [x for x in (best_self, best_cross) if x is not None]
    G = min(cands) if cands else None

    # pairs not evaluated exactly
    rounding = 4 * 2.0 ** -53 * (2.0 + 2 * float(np.abs(uv).max()))
    lo_rest = min(tau, rest_float) - 2 * drift - rounding
    neg = min([0] + list(cross.values()))
    bound_rest = lo_rest + (ncomp - 1) * float(neg) * scale * (1 + 1e-12)
    if spread is not None:
        bound_rest = max(bound_rest,
                         lo_rest - float(spread) * scale * (1 + 1e-12))
    if status == "neg":
        return False, 0.0
    unique = bool((G is None or G > 0) and bound_rest > 0)
    gap = np.inf if G is None else float(G) * scale
    return unique, min(gap, bound_rest)


def _solve(lib, Zx, Zy, count_x, count_y, init_keys, tol, max_rounds,
           device, verbose):
    t0 = time.time()
    nx, ny, n = Zx.shape[0], Zy.shape[0], Zx.shape[1]
    NX, NY = int(count_x.sum()), int(count_y.sum())
    sup = np.ascontiguousarray(count_x.astype(np.int64) * NY)
    dem = np.ascontiguousarray(count_y.astype(np.int64) * NX)
    bits = _cost_bits(nx, ny)
    chunk = max(1024, min(2 ** 27 // ny, 2 ** 27 // n))
    Y = S._Units(Zy, device)
    torch.cuda.empty_cache()
    X = S._Units(Zx, device, 0.7 * torch.cuda.mem_get_info(device)[0]
                 - 12 * chunk * ny - 2 ** 30)
    prices = S._sinkhorn_prices(X, Y, count_x / NX, count_y / NY, chunk,
                                _SCHEDULE)
    if prices is None:
        raise _Fallback("no room on the GPU for the r matrix")
    u, v = prices
    rows, cols = S._north_west_corner(sup, dem)
    extra = rows.astype(np.int64) * ny + cols
    if init_keys is not None:
        extra = np.concatenate([extra, np.asarray(init_keys, np.int64)])
    keys = _start_list(X, Y, u, v, _MULT * (nx + ny),
                       int(np.ceil(ny / nx)) + 4, int(np.ceil(nx / ny)) + 4,
                       extra, chunk)
    # pairs in the order the LP holds them
    rows, cols = keys // ny, keys % ny
    cost = 1.0 - S._pair_r(X, Y, rows, cols)
    lp = _ListLP(lib, nx, ny, sup, dem, bits, u.double().cpu().numpy(),
                 v.double().cpu().numpy())
    del u, v
    if verbose:
        print(f"    fast start: {len(keys)} pairs, "
              f"{time.time() - t0:.1f}s", flush=True)
    try:
        lp.add(rows, cols, _icost(cost, bits))
        for rnd in range(max_rounds):
            t1 = time.time()
            flow, u, v = lp.solve()
            t2 = time.time()
            near, near_cost, viol, rest = _check(X, Y, u, v, keys, tol,
                                                 chunk)
            if verbose:
                print(f"    fast round {rnd}: {len(rows)} pairs, LP "
                      f"{t2 - t1:.1f}s, check {time.time() - t2:.1f}s, "
                      f"{int(viol.sum())} added", flush=True)
            if not viol.any():
                break
            new = near[viol]
            lp.add(new // ny, new % ny, _icost(near_cost[viol], bits))
            rows = np.concatenate([rows, new // ny])
            cols = np.concatenate([cols, new % ny])
            cost = np.concatenate([cost, near_cost[viol]])
            keys = np.union1d(keys, new)
        else:
            raise _Fallback(f"no optimum after {max_rounds} rounds")
    finally:
        lp.free()
    t1 = time.time()
    keep = flow > 0
    off = ~keep
    ar = np.concatenate([rows[off], near // ny])
    ac = np.concatenate([cols[off], near % ny])
    cost_a = np.concatenate([cost[off], near_cost])
    unique, gap = _cycle_gap(nx, ny, rows[keep], cols[keep], cost[keep],
                             ar, ac, cost_a, cost_a - u[ar] - v[ac], rest,
                             u, v)
    if verbose:
        print(f"    fast certificate: unique {unique}, gap {gap:.2e}, "
              f"{time.time() - t1:.1f}s", flush=True)
    if not unique:
        raise _Fallback("the optimum is not certified unique")
    # the plan as the shortlist solver builds it, pairs in key order
    order = np.argsort(rows[keep] * ny + cols[keep])
    return sp.csr_matrix(
        (flow[keep][order].astype(np.float64) / (NX * NY),
         (rows[keep][order], cols[keep][order])), shape=(nx, ny))


def exact_plan_fast(Zx, Zy, count_x, count_y, init_keys=None, tol=1e-9,
                    max_rounds=1000, device=None, verbose=False):
    """Exact OT plan as exact_plan_shortlist, or None (see the top).

    Zx, Zy: z-scores (units x images) of the distinct units; count_x,
    count_y: how many units each stands for; init_keys: extra start
    pairs i * ny + j. Returns a sparse plan (nx x ny) only when it is
    certified to be the unique optimum.
    """
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        if device.type != "cuda":
            raise _Fallback("it needs a CUDA device")
        lib = _load_library()
        # float32 passes without TF32 (their error bound assumes true
        # float32), as in exact_plan_shortlist
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device.type, enabled=False):
            return _solve(lib, Zx, Zy, count_x, count_y, init_keys, tol,
                          max_rounds, device, verbose)
    except (_Fallback, RuntimeError, ValueError, OSError) as e:
        # torch.cuda.OutOfMemoryError is a RuntimeError
        print(f"    fast solver: {e}; using the shortlist solver",
              flush=True)
        return None
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        if device.type == "cuda":
            torch.cuda.empty_cache()
