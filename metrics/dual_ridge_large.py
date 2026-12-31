"""Linear readouts fitted in dual form, for large behavioral sets.

Pathfinder, LaMem and I-RAVEN have about 50,000 fit items. At that size
the readout keeps only the kernel between all items and the fit items,
and fits each lam with one Cholesky factorisation instead of an eigh.
Optionally lam is picked from a float32 eigh on the GPU, which is much
faster; the final refit is float64 either way.

Otherwise the recipe is the one in dual_ridge.py: features centred on the
fit items, float32 products summed in float64, the kernel centred on the
training items, alpha = lam x mean training diagonal, lam picked from
LAMBDAS on validation items (ties go to the larger lam), then a refit on
train + validation at that lam.
"""
import warnings
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .dual_ridge import LAMBDAS, FullFeatureMetric

KINDS = ('class', 'choice', 'regress')
ROWS = 8192  # rows per block when predicting


def fit_kernel(source, other=None, chunk_size: int = 8192) -> np.ndarray:
    """Return K = [source; other] source^T, shape (n_source + n_other, n_source).

    Each feature column is centred with its float64 mean over the source
    (fit) items. Products are float32 with TF32 off and are summed in
    float64. Non-finite values are set to 0 with a warning. Uses the GPU
    when one is available.
    """
    x = np.asarray(source)
    parts = [x.reshape(len(x), -1)]
    if other is not None and len(other):
        o = np.asarray(other)
        parts.append(o.reshape(len(o), -1))
    width = parts[0].shape[1]
    if any(p.shape[1] != width for p in parts):
        raise ValueError('source and other need the same number of features.')
    n_fit = len(parts[0])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    K = np.zeros((sum(len(p) for p in parts), n_fit))
    n_bad = 0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, width, chunk_size):
            block = np.concatenate([p[:, start:start + chunk_size]
                                    for p in parts]).astype(np.float64)
            bad = ~np.isfinite(block)
            if bad.any():
                n_bad += int(bad.sum())
                block[bad] = 0.0
            block -= block[:n_fit].mean(axis=0)
            block = torch.from_numpy(block.astype(np.float32)).to(device)
            K += (block @ block[:n_fit].T).cpu().numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    if n_bad:
        warnings.warn(f'{n_bad} non-finite feature values set to 0.')
    return K


def option_table(items: np.ndarray) -> np.ndarray:
    """Positions of each item's options, shape (n_items, n_options).

    Rows that share an item id are the options of one item, kept in row
    order.
    """
    codes, names = pd.factorize(items)
    counts = np.bincount(codes)
    if not (counts == counts[0]).all():
        raise ValueError('Every item needs the same number of options.')
    return np.argsort(codes, kind='stable').reshape(len(names), counts[0])


class SplitScorer:
    """Scores readout outputs for one split of items.

    kind 'class': accuracy (a class without training items is an error).
    kind 'choice': each item has several option rows, exactly one with
    target 1; the share of items whose right option scores highest.
    kind 'regress': Spearman rho between the readout and the target.
    """

    def __init__(self, kind: str, target: np.ndarray,
                 classes: Optional[Sequence] = None,
                 items: Optional[np.ndarray] = None):
        self.kind = kind
        if kind == 'class':
            column = {c: k for k, c in enumerate(classes)}
            self.code = np.array([column.get(c, -1) for c in target])
        elif kind == 'choice':
            self.target = np.asarray(target).astype(np.int64)
            self.options = option_table(items)
            if (self.target[self.options].sum(axis=1) != 1).any():
                raise ValueError('Every item needs exactly one right option.')
        else:
            self.target = np.asarray(target, dtype=np.float64)

    def __call__(self, scores: np.ndarray) -> float:
        if self.kind == 'class':
            return float((scores.argmax(axis=1) == self.code).mean())
        if self.kind == 'choice':
            S = scores[:, 0][self.options]
            pick = self.options[np.arange(len(S)), S.argmax(axis=1)]
            return float(self.target[pick].mean())
        return float(stats.spearmanr(scores[:, 0], self.target)[0])


def targets(kind: str, target: np.ndarray, classes=None) -> np.ndarray:
    """Training targets: one-hot classes, or one column of values."""
    if kind == 'class':
        column = {c: k for k, c in enumerate(classes)}
        Y = np.zeros((len(target), len(classes)))
        for i, c in enumerate(target):
            if c in column:
                Y[i, column[c]] = 1.0
        return Y
    return np.asarray(target, dtype=np.float64)[:, None]


def better(value: float, best: Optional[float]) -> bool:
    """True if value beats best. Ties go to the later (larger) lam."""
    if value != value:
        return False
    return best is None or value >= best


def block(K: np.ndarray, rows, cols, device, dtype=torch.float64):
    """K[rows][:, cols] as a tensor on device, moved 4,096 rows at a time."""
    out = torch.empty((len(rows), len(cols)), dtype=dtype, device=device)
    cols = torch.as_tensor(np.asarray(cols), device=device)
    for a in range(0, len(rows), 4096):
        chunk = torch.from_numpy(K[np.asarray(rows[a:a + 4096])]).to(device)
        out[a:a + len(chunk)] = chunk[:, cols]
    return out


def centre_train(Ktt: torch.Tensor, others=()):
    """Centre Ktt and every other block (rows x train) in place, with the
    means over the training rows. Returns the means (m, mm)."""
    m = Ktt.mean(dim=0)
    mm = m.mean()
    for Ko in others:
        centre_rows(Ko, m, mm)
    Ktt.sub_(m[None, :]).sub_(m[:, None]).add_(mm)
    return m, mm


def centre_rows(Ko: torch.Tensor, m, mm):
    """Centre a rows x train block in place (each row by its own mean)."""
    mo = Ko.mean(dim=1)
    Ko.sub_(m[None, :]).sub_(mo[:, None]).add_(mm)


def cholesky_coef(Ktt, diagonal, Yc, alpha: float):
    """(Ktt + alpha I)^-1 Yc by one Cholesky, or None if Ktt + alpha I is
    not positive definite. Ktt's diagonal is restored afterwards."""
    Ktt.diagonal().copy_(diagonal + alpha)
    L, info = torch.linalg.cholesky_ex(Ktt)
    Ktt.diagonal().copy_(diagonal)
    if int(info) != 0:
        return None
    return torch.cholesky_solve(Yc, L)


def predict(K, rows, cols, m, mm, coef, ybar) -> np.ndarray:
    """Readout outputs for rows, in blocks, each centred like the fit."""
    out = [np.zeros((0, coef.shape[1]))]
    for a in range(0, len(rows), ROWS):
        Ko = block(K, rows[a:a + ROWS], cols, coef.device)
        centre_rows(Ko, m, mm)
        out.append((Ko @ coef + ybar).cpu().numpy())
    return np.concatenate(out)


def float64_search(K, train, val, Y, score_val, lambdas, device):
    """Cholesky fit at every lam on the train items, scored on val.

    A lam where the kernel plus alpha is not positive definite is skipped.
    Returns (best position, val path, test predictor).
    """
    Ktt, Kvt = block(K, train, train, device), block(K, val, train, device)
    if not (torch.isfinite(Ktt).all() and torch.isfinite(Kvt).all()):
        raise ValueError('The kernel has non-finite values.')
    m, mm = centre_train(Ktt, [Kvt])
    scale = float(torch.diagonal(Ktt).sum() / len(train))
    diagonal = Ktt.diagonal().clone()
    Y = torch.as_tensor(Y, device=device)
    ybar = Y.mean(dim=0)
    Yc = Y - ybar
    path, best, best_value, best_coef = [], -1, None, None
    for k, lam in enumerate(lambdas):
        coef = cholesky_coef(Ktt, diagonal, Yc, float(lam) * scale)
        if coef is None:
            path.append(np.nan)
            continue
        value = score_val((Kvt @ coef + ybar).cpu().numpy())
        path.append(value)
        if better(value, best_value):
            best, best_value, best_coef = k, value, coef
    if best < 0:
        raise RuntimeError('The Cholesky failed at every lam.')
    del Ktt, Kvt

    def predict_test(rows):
        return predict(K, rows, train, m, mm, best_coef, ybar)
    return best, path, predict_test


def sum64(A: torch.Tensor, dim: int) -> torch.Tensor:
    """Float64 sum of a float32 matrix over dim, in 4,096-row blocks."""
    if dim == 0:
        total = torch.zeros(A.shape[1], dtype=torch.float64, device=A.device)
        for a in range(0, A.shape[0], 4096):
            total += A[a:a + 4096].double().sum(dim=0)
        return total
    return torch.cat([A[a:a + 4096].double().sum(dim=1)
                      for a in range(0, A.shape[0], 4096)])


def centre_rows32(Ko: torch.Tensor, m, mm):
    """centre_rows for float32 blocks, row means summed in float64."""
    mo = (sum64(Ko, 1) / Ko.shape[1]).float()
    Ko.sub_(m[None, :]).sub_(mo[:, None]).add_(mm)


def float32_search(K, train, val, Y, score_val, lambdas, device):
    """Float32 eigh of the centred train kernel, every lam scored on val.

    As BBScore's GPU kernel ridge: eigenvalues clipped at 0 and the
    eigenvector closest to the constant vector left out (the centred
    kernel has no variance along it). Runs on the GPU when one is
    available. Returns (best position, val path, test predictor).
    """
    Ktt = block(K, train, train, device, torch.float32)
    if not torch.isfinite(Ktt).all():
        raise ValueError('The kernel has non-finite values.')
    m = sum64(Ktt, 0) / len(train)
    m, mm = m.float(), m.mean().float()
    Ktt.sub_(m[None, :]).sub_(m[:, None]).add_(mm)
    scale = float(Ktt.diagonal().double().sum() / len(train))
    Y = torch.as_tensor(Y, device=device)
    ybar = Y.mean(dim=0)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        eigenvalues, Q = torch.linalg.eigh(Ktt)
        del Ktt
        constant = int(Q.sum(dim=0).abs().argmax())
        eigenvalues = eigenvalues.clamp(min=0)
        QtY = Q.T @ (Y - ybar).float()

        def coef_in_eigenbasis(alpha):
            w = 1.0 / (eigenvalues + alpha)
            w[constant] = 0.0
            return w[:, None] * QtY

        Kvt = block(K, val, train, device, torch.float32)
        centre_rows32(Kvt, m, mm)
        KvQ = Kvt @ Q
        del Kvt
        path, best, best_value = [], -1, None
        for k, lam in enumerate(lambdas):
            z = coef_in_eigenbasis(float(lam) * scale)
            value = score_val((KvQ @ z).double().add_(ybar).cpu().numpy())
            path.append(value)
            if better(value, best_value):
                best, best_value = k, value
        if best < 0:
            raise RuntimeError('No lam gave a finite validation score.')
        coef = Q @ coef_in_eigenbasis(float(lambdas[best]) * scale)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    del Q, KvQ

    def predict_test(rows):
        out = [np.zeros((0, coef.shape[1]))]
        for a in range(0, len(rows), ROWS):
            Ko = block(K, rows[a:a + ROWS], train, device, torch.float32)
            centre_rows32(Ko, m, mm)
            out.append((Ko @ coef).double().add_(ybar).cpu().numpy())
        return np.concatenate(out)
    return best, path, predict_test


def large_readout(K: np.ndarray, target: np.ndarray, train: np.ndarray,
                  val: np.ndarray, test: np.ndarray, kind: str,
                  items: Optional[np.ndarray] = None,
                  search: str = 'float64', float64_device: str = 'cpu',
                  lambdas: np.ndarray = LAMBDAS) -> Dict:
    """Fit on train, pick lam on val, refit on train + val, score test.

    K: kernel between all items (rows) and the fit items (columns), as
    fit_kernel returns; train and val index its columns, test its rows.
    target: label, 0/1 right-option flag or value of every row of K.
    items: item id of every row (kind 'choice' only).
    search: 'float64' (Cholesky at every lam, on float64_device) or
    'float32' (float32 eigh, on the GPU when one is available).
    The refit is always a float64 Cholesky on float64_device, at the
    picked lam or the next lam up where the kernel is positive definite.
    """
    if kind not in KINDS:
        raise ValueError(f'Unknown kind {kind!r}; use one of {KINDS}.')
    if search not in ('float64', 'float32'):
        raise ValueError(f'Unknown search {search!r}.')
    target = np.asarray(target)
    classes = sorted(set(target[train])) if kind == 'class' else None
    if kind == 'class' and not set(target[val]) <= set(classes):
        raise ValueError('A validation class has no training items.')
    scorers = {}
    for split, rows in (('val', val), ('test', test)):
        scorers[split] = SplitScorer(
            kind, target[rows], classes,
            None if items is None else np.asarray(items)[rows])

    Y = targets(kind, target[train], classes)
    if search == 'float64':
        best, path, predict_fit = float64_search(
            K, train, val, Y, scorers['val'], lambdas, float64_device)
    elif torch.cuda.is_available():
        try:
            best, path, predict_fit = float32_search(
                K, train, val, Y, scorers['val'], lambdas, 'cuda')
        except torch.OutOfMemoryError:
            warnings.warn('Out of GPU memory in the float32 search; '
                          'using the CPU.')
            torch.cuda.empty_cache()
            best, path, predict_fit = float32_search(
                K, train, val, Y, scorers['val'], lambdas, 'cpu')
    else:
        best, path, predict_fit = float32_search(
            K, train, val, Y, scorers['val'], lambdas, 'cpu')
    test_scores_fit = predict_fit(test)
    score_fit = scorers['test'](test_scores_fit)
    del predict_fit

    both = np.concatenate([train, val])
    K2 = block(K, both, both, float64_device)
    m2, mm2 = centre_train(K2)
    scale = float(torch.diagonal(K2).sum() / len(both))
    diagonal = K2.diagonal().clone()
    Y2 = torch.as_tensor(targets(kind, target[both], classes),
                         device=float64_device)
    ybar2 = Y2.mean(dim=0)
    Yc2 = Y2 - ybar2
    k = best
    coef = cholesky_coef(K2, diagonal, Yc2, float(lambdas[k]) * scale)
    while coef is None and k + 1 < len(lambdas):
        k += 1
        coef = cholesky_coef(K2, diagonal, Yc2, float(lambdas[k]) * scale)
    if coef is None:
        raise RuntimeError('The refit Cholesky failed at every lam from '
                           'the picked one up.')
    del K2
    test_scores = predict(K, test, both, m2, mm2, coef, ybar2)
    return {
        'lam': float(lambdas[best]),
        'lam_refit': float(lambdas[k]),
        'val_score': path[best],
        'val_path': np.array(path),
        'n_failed_lams': int(np.isnan(path).sum()),
        'score_fit': score_fit,
        'score': scorers['test'](test_scores),
        'test_scores': test_scores,
        'test_scores_fit': test_scores_fit,
        'classes': None if classes is None else np.array(classes),
    }


class DualRidgeLargeReadout(FullFeatureMetric):
    """Readout of one layer on a large set with a validation split.

    For Pathfinder (kind 'class'), I-RAVEN (kind 'choice': each of the 8
    answer options of a puzzle is a row with target 1 for the right one,
    and the option with the highest readout is the model's answer) and
    LaMem (kind 'regress': memorability, scored by Spearman rho).

    source, target: the fit items (train and validation) and targets.
    test_source, test_target: the test items and targets.
    val_index: positions of the validation items inside source.
    items, test_items: puzzle id of every row (kind 'choice' only).

    The score is the test score of the refit on train + validation
    ('score'); the train-only fit is kept as 'score_fit'.
    test_groups: optional group of every test row (for example I-RAVEN's
    7 puzzle layouts); each group is then also scored on its own
    ('group', 'group_score', 'group_score_fit').
    search: 'float64' or 'float32' (see large_readout).
    float64_device: where the float64 Cholesky runs. 'cpu' by default;
    'cuda' is faster on cards with fast float64 and room for three
    n_fit x n_fit float64 matrices.
    """

    def __init__(self, val_index: Sequence[int], kind: str = 'class',
                 items: Optional[Sequence] = None,
                 test_items: Optional[Sequence] = None,
                 test_groups: Optional[Sequence] = None,
                 search: str = 'float64', float64_device: str = 'cpu',
                 lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        if kind not in KINDS:
            raise ValueError(f'Unknown kind {kind!r}; use one of {KINDS}.')
        if kind == 'choice' and (items is None or test_items is None):
            raise ValueError("kind 'choice' needs items and test_items.")
        self.val_index = np.asarray(val_index)
        self.kind = kind
        self.items = None if items is None else np.asarray(items)
        self.test_items = (None if test_items is None
                           else np.asarray(test_items))
        self.test_groups = (None if test_groups is None
                            else np.asarray(test_groups))
        self.search = search
        self.float64_device = float64_device
        self.lambdas = np.asarray(lambdas, dtype=np.float64)

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        if test_source is None or test_target is None:
            raise ValueError('DualRidgeLargeReadout needs test items.')
        n_fit, n_test = len(source), len(test_source)
        is_val = np.zeros(n_fit, dtype=bool)
        is_val[self.val_index] = True
        train, val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        test = n_fit + np.arange(n_test)
        target = np.concatenate([np.asarray(target).ravel(),
                                 np.asarray(test_target).ravel()])
        items = None
        if self.kind == 'choice':
            items = np.concatenate([self.items, self.test_items])
        K = fit_kernel(source, test_source)
        out = large_readout(K, target, train, val, test, self.kind, items,
                            self.search, self.float64_device, self.lambdas)
        out.update(n_train=len(train), n_val=len(val), n_test=n_test)
        if self.test_groups is not None:
            out.update(self.group_scores(out, target[test]))
        return out

    def group_scores(self, out: Dict, test_target: np.ndarray) -> Dict:
        """Test score of each group of test rows, refit and train-only."""
        names = sorted(set(self.test_groups))
        scores = {'group_score': [], 'group_score_fit': []}
        for name in names:
            rows = np.flatnonzero(self.test_groups == name)
            scorer = SplitScorer(
                self.kind, test_target[rows], out['classes'],
                None if self.test_items is None else self.test_items[rows])
            scores['group_score'].append(scorer(out['test_scores'][rows]))
            scores['group_score_fit'].append(
                scorer(out['test_scores_fit'][rows]))
        return {'group': np.array(names),
                **{key: np.array(value) for key, value in scores.items()}}

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        # Task scores have no ceiling; they are returned as they are.
        return self.compute_raw(source, target, test_source, test_target)
