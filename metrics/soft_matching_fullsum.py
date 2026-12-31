"""Soft matching as in Khosla & Williams (2023): one pass, full sum.

`soft_matching_pairwise` matches on training images and scores on
held-out images (10 folds, or the benchmark's test set), then reports
the median over brain units. This metric follows the paper instead,
the way RSA and CKA use a dataset:

1. Each image is used once. The plan is matched on all images and
   scored on the same images (with a test set, on the test images
   only). There are no folds.

2. The score is the full sum: the mean over brain units of each unit's
   plan-weighted correlation, which equals sum_ij P_ij r_ij, the
   paper's soft-matching correlation (1 - the optimal cost). Any
   optimal plan gives the same full sum.

3. Why the result also holds "sharing" numbers: the plan makes the
   brain units share the model units. Each model unit gives out only
   its own share of weight. When many brain units have the same best
   model units, only some of them get those units and the rest get
   worse ones. A low score for a brain unit can then mean "its best
   match went to another brain unit", not "the model has no good match
   for it". The full sum alone cannot tell these apart. Seen on
   VideoSwin-B layers.2 and Triple-N IT: the trained model has better
   best matches than the same network with random weights (mean best
   r 0.206 vs 0.185), but a lower full sum (0.150 vs 0.160).

   The sharing numbers need no second solve. They use the same images
   and correlations as the plan, but each brain unit picks its model
   units on its own. With k = n_model_units / n_brain_units (the model
   units' worth of weight each brain unit gets in the plan):

   unshared       each brain unit's best score when nothing has to be
                  shared: the mean of its k largest correlations. It is
                  never below the unit's full-sum score.
   best1          each brain unit's largest correlation, and the model
                  unit that gives it (best1_unit).
   picks          how many different model units the brain units pick
                  as their best, per brain unit (1: no two brain units
                  pick the same one). picks_groups counts picks whose
                  responses correlate above 0.8 / 0.9 / 0.95 as one.
   topk_overlap   per brain unit, the share of its top ceil(k) model
                  units that are also among another brain unit's top
                  ceil(k).

   unshared minus the full-sum score is what sharing cost each brain
   unit; best1 and picks say whether the brain units want the same
   few model units.
"""
import math
import time
from typing import Dict, Optional, Union

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .soft_matching_pairwise import PairwiseSoftMatchingMetric
from .utils import ceiling_for

_GiB = 2 ** 30

# picks whose responses correlate above these count as one
_COPY_R = (0.8, 0.9, 0.95)


def _zscore_t(B):
    # z-scores of the columns of B (images x units, float64 tensor), as
    # soft_matching_pairwise._zscore: population std; constant columns
    # get 0, i.e. correlation 0 with everything.
    std = B.std(dim=0, unbiased=False)
    ok = (std > 0) & (B.amax(dim=0) > B.amin(dim=0))
    B = B - B.mean(dim=0)
    return torch.where(ok, B / torch.where(ok, std, 1.0), 0.0)


def _top_k(X, Yz, K, device, budget):
    # The K largest correlations of each brain unit, largest first, and
    # the model units that give them. A block of model units at a time;
    # the block fits in `budget` bytes.
    n, nx = X.shape
    ny = Yz.shape[1]
    m = int(max(1024, min(nx, (budget - K * ny * 24) // (n * 32 + ny * 28))))
    top_r = torch.empty((0, ny), dtype=torch.float32, device=device)
    top_i = torch.empty((0, ny), dtype=torch.int64, device=device)
    for a in range(0, nx, m):
        b = min(nx, a + m)
        Z = _zscore_t(torch.from_numpy(np.ascontiguousarray(X[:, a:b])).to(
            device, torch.float64)).float()
        r = torch.cat([top_r, Z.T @ Yz / n])
        idx = torch.arange(a, b, device=device)[:, None].expand(-1, ny)
        i = torch.cat([top_i, idx])
        del Z, idx
        top_r, pos = torch.topk(r, min(K, len(r)), dim=0)
        top_i = torch.gather(i, 0, pos)
        del r, i, pos
    return top_r, top_i


def _copy_groups(X, units, device, block=512):
    # {t: number of groups} of the model units `units` (distinct), two
    # units joined when their responses correlate above t.
    n, u = X.shape[0], len(units)
    Z = _zscore_t(torch.from_numpy(np.ascontiguousarray(X[:, units])).to(
        device, torch.float64))
    label = {t: np.arange(u) for t in _COPY_R}
    for a in range(0, u, block):
        e = min(u, a + block)
        C = Z[:, a:e].T @ Z / n                      # rows a..e-1
        upper = (torch.arange(u, device=device)[None, :]
                 > torch.arange(a, e, device=device)[:, None])
        for t in _COPY_R:
            rows, cols = ((C > t) & upper).nonzero(as_tuple=True)
            if len(rows):
                lab = label[t]
                g = csr_matrix((np.ones(len(rows), dtype=np.int8),
                                (lab[rows.cpu().numpy() + a],
                                 lab[cols.cpu().numpy()])), shape=(u, u))
                label[t] = connected_components(g, directed=False)[1][lab]
        del C, upper
    return {t: len(np.unique(label[t])) for t in _COPY_R}


def sharing_scores(source, target, scores, device="cpu", budget=2 * _GiB):
    """The sharing numbers of one pass (see the module docstring).

    source (images x model units) and target (images x brain units) are
    the pass's images; scores are the pass's per-brain-unit full-sum
    scores. Correlations as in the plan's cost (float64 z-scores); the
    products in float32 with TF32 off."""
    n = source.shape[0]
    X = np.asarray(source).reshape(n, -1)
    nx, ny = X.shape[1], target.shape[1]
    k = nx / ny
    kf = math.floor(k)
    K = max(1, math.ceil(k))
    device = torch.device(device)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Yz = _zscore_t(torch.from_numpy(
            np.array(target, dtype=np.float64)).to(device)).float()
        top_r, top_i = _top_k(X, Yz, K, device, budget)
        del Yz
        top_r = top_r.double()
        # mean of the k largest: the floor(k) largest in full, the next
        # one by the fraction left over
        unshared = top_r[:kf].sum(dim=0)
        if k > kf:
            unshared = unshared + (k - kf) * top_r[kf]
        unshared = (unshared / k).cpu().numpy()
        best1 = top_r[0].cpu().numpy()
        best1_unit = top_i[0].cpu().numpy()
        count = torch.bincount(top_i.flatten(), minlength=nx)
        overlap = (count[top_i] >= 2).double().mean(dim=0).cpu().numpy()
        topk_distinct = int((count > 0).sum()) / (len(top_i) * ny)
        del top_r, top_i, count
        picks = np.unique(best1_unit)
        groups = _copy_groups(X, picks, device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return {
        "k": k,
        "unshared": unshared,
        "unshared_mean": float(unshared.mean()),
        "best1": best1,
        "best1_unit": best1_unit,
        "best1_mean": float(best1.mean()),
        "picks": len(picks) / ny,
        "picks_groups": {t: g / ny for t, g in groups.items()},
        "topk_overlap": overlap,
        "topk_overlap_mean": float(overlap.mean()),
        "topk_distinct": topk_distinct,
        # min over brain units of unshared - full-sum score; below 0
        # (beyond rounding) means the correlations here are not the
        # plan's
        "check_min": float(
            (unshared - np.asarray(scores, dtype=np.float64)).min()),
    }


class FullSumSoftMatchingMetric(PairwiseSoftMatchingMetric):
    def __init__(self, sharing: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.sharing = sharing

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        # stratify_on only shapes folds; there are none here.
        if test_source is not None:
            source, target = test_source, test_target
        return {"pearson": self._one_pass(source, target)}

    def _one_pass(self, source, target):
        # Match and score on the same images: (1, n_target_units).
        return super().compute_raw(source, target, source, target)["pearson"]

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:
        raw = self.compute_raw(
            source, target, test_source, test_target, stratify_on)
        out = self._summarize(raw)
        if self.sharing:
            if test_source is not None:
                source, target = test_source, test_target
            out["sharing"] = self.sharing_scores(
                source, target, raw["pearson"][0])
        return out

    def sharing_scores(self, source, target, scores):
        # On the GPU when it has room for the blocks plus 2 GiB, else
        # (or after running out of GPU memory) on the CPU.
        n, ny = target.shape
        device, budget = torch.device("cpu"), 2 * _GiB
        if torch.cuda.is_available() and (
                self.device is None
                or torch.device(self.device).type == "cuda"):
            gpu = torch.device(self.device or "cuda")
            room = torch.cuda.mem_get_info(gpu)[0] - 2 * _GiB - 12 * n * ny
            if room >= _GiB:
                device, budget = gpu, min(2 * _GiB, room)
        t0 = time.time()
        try:
            out = sharing_scores(source, target, scores, device, budget)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            device = torch.device("cpu")
            out = sharing_scores(source, target, scores, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[SoftMatchingFullSum] sharing: {out['k']:.2f} model units per "
              f"brain unit, {device}, {time.time() - t0:.1f}s", flush=True)
        return out

    def compute_test_sets(self, source, target, test_sets, ceilings=None):
        # One pass on each test set's own images. ceilings as in
        # PairwiseSoftMatchingMetric.compute_test_sets.
        out = {}
        for name, (ts, tt) in test_sets.items():
            with self._ceiling_as(None if ceilings is None
                                  else ceilings[name]):
                out[name] = self.compute(source, target, ts, tt)
        return out

    def _summarize(self, raw_scores):
        # final_*: the mean over brain units (the full sum). The ceiled
        # full sum divides by the mean ceiling (in r form), not unit by
        # unit: units with near-zero ceilings would dominate a mean of
        # ratios.
        out = {}
        for key, value in raw_scores.items():
            mean = float(np.mean(value))
            ceiling = (1.0 if self.ceiling is None else float(np.mean(
                ceiling_for(self.ceiling, self.score_kind(key)))))
            out.update({
                f"raw_{key}": value,
                f"ceiled_{key}": self.apply_ceiling(value, key),
                f"final_{key}": mean / ceiling,
                f"final_unceiled_{key}": mean,
            })
        return out
