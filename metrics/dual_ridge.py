"""Linear readouts fitted in dual form, for behavioral benchmarks.

A behavioral benchmark asks how well a linear readout of one model layer
does a task. Training sets are small (hundreds to tens of thousands of
items) while layers are wide (up to hundreds of thousands of units), so
the readout is fitted in dual form: everything comes from the
item-by-item kernel K = X X^T, never from a units-by-units matrix.

Every readout here follows one recipe, so scores compare across models
and layers:

* K is built from float32 products summed in float64 (TF32 off), after
  centring each feature column in float64. Video features are first
  normalised frame by frame and left uncentred (see frame_layer_norm).
* K is centred again with the means over the training items, so the
  readout ignores a constant shift of the features.
* The penalty is ``lam`` times the mean diagonal of the centred training
  kernel, so it ignores the overall scale of the features.
* ``lam`` is chosen from ``LAMBDAS`` on validation items, or by 5-fold
  cross-validation when a set has none. Ties go to the larger ``lam``.
"""
import warnings
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import scipy.linalg
from scipy import stats

from .base import BaseMetric

# 10^-6 ... 10^4 in half-decade steps, written out so that every machine
# uses exactly the same values.
LAMBDAS = np.array([
    1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05,
    0.0001, 0.00031622776601683794, 0.001, 0.0031622776601683794,
    0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
    3.1622776601683795, 10.0, 31.622776601683793, 100.0,
    316.22776601683796, 1000.0, 3162.2776601683795, 10000.0,
])


class FullFeatureMetric(BaseMetric):
    """Base of the readout metrics of the behavioral benchmarks.

    They read every feature column, and video features as one row per
    frame, (videos, frames, units). BenchmarkScore.add_metric sets the
    feature extractor up for that when one of these metrics is added.
    """

    flat_frames = True
    full_width = True


def linear_kernel(*parts, centre: bool = True, float64: bool = False,
                  chunk_size: int = 8192) -> np.ndarray:
    """Return K = X X^T, where X stacks the given parts row-wise.

    Each part is an array of shape (n_items, ...) or a pair (array, rows)
    that uses only those rows. Everything after the first axis is
    flattened. Non-finite values are set to 0 with a warning. Works on
    column chunks, so memory stays near one chunk plus K. Uses the GPU
    when one is available.

    By default each column is centred over all rows and the products are
    float32. centre=False keeps the features as they are; float64=True
    makes the products float64.
    """
    arrays, rows = [], []
    for part in parts:
        x, r = part if isinstance(part, tuple) else (part, None)
        x = np.asarray(x)
        arrays.append(x.reshape(len(x), -1))
        rows.append(np.arange(len(x)) if r is None else np.asarray(r))
    width = arrays[0].shape[1]
    if any(x.shape[1] != width for x in arrays):
        raise ValueError('All parts need the same number of features.')
    n = sum(len(r) for r in rows)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    K = np.zeros((n, n))
    n_bad = 0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, width, chunk_size):
            block = np.concatenate([x[r, start:start + chunk_size]
                                    for x, r in zip(arrays, rows)])
            block = block.astype(np.float64)
            bad = ~np.isfinite(block)
            if bad.any():
                n_bad += int(bad.sum())
                block[bad] = 0.0
            if centre:
                block -= block.mean(axis=0)
            if not float64:
                block = block.astype(np.float32)
            block = torch.from_numpy(block).to(device)
            K += (block @ block.T).cpu().numpy().astype(np.float64)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    if n_bad:
        warnings.warn(f'{n_bad} non-finite feature values set to 0.')
    return (K + K.T) / 2


def centre_kernel(K: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Centre the rows and columns of K with the means over train items."""
    m = K[train].mean(axis=0)
    return K - m[None, :] - m[:, None] + m[train].mean()


def one_hot(labels: np.ndarray, classes: Sequence) -> np.ndarray:
    """One column per class. Labels not in classes get an all-zero row."""
    column = {c: k for k, c in enumerate(classes)}
    Y = np.zeros((len(labels), len(classes)))
    for i, c in enumerate(labels):
        if c in column:
            Y[i, column[c]] = 1.0
    return Y


def pick_lambda(val_scores: Sequence[float]) -> int:
    """Position of the best validation score. Ties go to the larger lam."""
    return max(range(len(val_scores)), key=lambda k: (val_scores[k], k))


class DualRidgeFit:
    """Ridge fit on the centred training kernel, shared by every lam.

    Kc: kernel centred on the training items (see centre_kernel).
    train: positions of the training items in Kc.
    Y: targets of the training items, shape (n_train, n_outputs).
    """

    def __init__(self, Kc: np.ndarray, train: np.ndarray, Y: np.ndarray):
        Ktt = Kc[np.ix_(train, train)]
        S, U = np.linalg.eigh(Ktt)
        if not np.isfinite(S).all():
            raise ValueError('The training kernel has non-finite '
                             'eigenvalues.')
        # The kernel is positive semi-definite up to rounding.
        self.S = np.clip(S, 0.0, None)
        self.U = U
        self.ybar = Y.mean(axis=0)
        self.UtY = U.T @ (Y - self.ybar)
        self.scale = np.trace(Ktt) / len(train)
        self.Kc = Kc
        self.train = train

    def predict(self, items: np.ndarray, lam: float) -> np.ndarray:
        """Predicted targets of the items (positions in Kc) at this lam."""
        alpha = lam * self.scale
        coef = self.U @ (self.UtY / (self.S + alpha)[:, None])
        return self.Kc[np.ix_(items, self.train)] @ coef + self.ybar


def accuracy(scores: np.ndarray, labels: np.ndarray,
             classes: Sequence) -> float:
    """Share of items whose highest-scoring class is their label."""
    predicted = np.asarray(classes)[scores.argmax(axis=1)]
    return float((predicted == labels).mean())


def fit_targets(labels: np.ndarray, kind: str):
    """Targets for a fit: one-hot over the classes present ('class'),
    or the values as one column ('value'). Returns (Y, classes)."""
    if kind == 'class':
        classes = sorted(set(labels))
        return one_hot(labels, classes), classes
    return np.asarray(labels, dtype=np.float64)[:, None], None


def readout(K: np.ndarray, train: np.ndarray, test: np.ndarray,
            labels: np.ndarray, kind: str, lam: float):
    """Fit on the train positions of K at lam and score the test positions.

    labels holds a label for every position of K. Returns (scores,
    classes): class scores (n_test, n_classes) for 'class', predicted
    values (n_test,) and None for 'value'.
    """
    Y, classes = fit_targets(labels[train], kind)
    fit = DualRidgeFit(centre_kernel(K, train), train, Y)
    scores = fit.predict(test, lam)
    return (scores, classes) if kind == 'class' else (scores[:, 0], None)


def inner_cv(K: np.ndarray, labels: np.ndarray, kind: str,
             lambdas: np.ndarray = LAMBDAS, n_folds: int = 5,
             seed: int = 42):
    """Pick lam by cross-validation over all items of K.

    Folds split a fixed random order of the items (RandomState(seed)).
    The criterion is pooled over all held-out items: the number correct
    for 'class', minus the summed squared error for 'value'. Ties go to
    the larger lam. Returns (position of the picked lam, criterion of
    every lam).
    """
    n = len(K)
    folds = np.array_split(np.random.RandomState(seed).permutation(n),
                           n_folds)
    criterion = np.zeros(len(lambdas))
    for held_out in folds:
        train = np.setdiff1d(np.arange(n), held_out)
        Y, classes = fit_targets(labels[train], kind)
        fit = DualRidgeFit(centre_kernel(K, train), train, Y)
        for k, lam in enumerate(lambdas):
            scores = fit.predict(held_out, lam)
            if kind == 'class':
                predicted = np.asarray(classes)[scores.argmax(axis=1)]
                criterion[k] += float((predicted == labels[held_out]).sum())
            else:
                error = scores[:, 0] - labels[held_out].astype(np.float64)
                criterion[k] -= float((error ** 2).sum())
    return pick_lambda(criterion), criterion


def float32_val_path(Kc: np.ndarray, train: np.ndarray, val: np.ndarray,
                     labels: np.ndarray, classes: Sequence,
                     lambdas: np.ndarray = LAMBDAS) -> list:
    """Validation accuracy of every lam from a float32 eigh.

    Faster and lighter than float64 for large training sets. Kc is the
    kernel centred on the train items. Runs on the GPU when one is
    available and falls back to the CPU if the GPU eigh fails.
    """
    Y = one_hot(labels[train], classes)
    ybar = Y.mean(axis=0).astype(np.float32)
    Yc = (Y - Y.mean(axis=0)).astype(np.float32)
    scale = np.trace(Kc[np.ix_(train, train)]) / len(train)
    Ktt = np.ascontiguousarray(Kc[np.ix_(train, train)], dtype=np.float32)
    Kvt = np.ascontiguousarray(Kc[np.ix_(val, train)], dtype=np.float32)
    classes = np.asarray(classes)
    if torch.cuda.is_available():
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            S, U = torch.linalg.eigh(torch.from_numpy(Ktt).cuda())
            S = torch.clamp(S, min=0.0)
            UtY = U.T @ torch.from_numpy(Yc).cuda()
            KvU = torch.from_numpy(Kvt).cuda() @ U
            del U
            yb = torch.from_numpy(ybar).cuda()
            path = []
            for lam in lambdas:
                w = UtY / (S + float(lam * scale))[:, None]
                predicted = (KvU @ w + yb).argmax(dim=1).cpu().numpy()
                path.append(float((classes[predicted] == labels[val]).mean()))
            return path
        except RuntimeError as error:
            warnings.warn(f'GPU eigh failed ({error}); using the CPU.')
            torch.cuda.empty_cache()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
    S, U = np.linalg.eigh(Ktt)
    S = np.clip(S, 0.0, None)
    UtY = U.T @ Yc
    KvU = Kvt @ U
    del U
    return [accuracy(KvU @ (UtY / (S + np.float32(lam * scale))[:, None])
                     + ybar, labels[val], classes)
            for lam in lambdas]


def cholesky_fit(Kc: np.ndarray, train: np.ndarray, Y: np.ndarray,
                 lam: float):
    """Float64 dual coefficients at one lam, by Cholesky of K + alpha I.

    Falls back to an eigh with eigenvalues clipped at 0 when K + alpha I
    is not positive definite. Returns (coef, ybar).
    """
    Ktt = Kc[np.ix_(train, train)]
    alpha = lam * np.trace(Ktt) / len(train)
    ybar = Y.mean(axis=0)
    A = np.array(Ktt, dtype=np.float64, order='F')
    A[np.diag_indices_from(A)] += alpha
    try:
        factor = scipy.linalg.cho_factor(A, lower=True, overwrite_a=True,
                                         check_finite=False)
        coef = scipy.linalg.cho_solve(factor, Y - ybar, check_finite=False)
    except np.linalg.LinAlgError:
        S, U = np.linalg.eigh(Ktt)
        S = np.clip(S, 0.0, None)
        coef = U @ ((U.T @ (Y - ybar)) / (S + alpha)[:, None])
    return coef, ybar


def classify(K: np.ndarray, labels: np.ndarray, train: np.ndarray,
             val: np.ndarray, test: np.ndarray,
             lambdas: np.ndarray = LAMBDAS, search: str = 'float64') -> Dict:
    """Fit on train, pick lam on val, then refit on train + val.

    A test item whose class has no training item counts as an error.
    Returns the picked lam, the validation accuracy of every lam, the
    test accuracy of the train-only fit (accuracy_fit) and of the refit
    on train + val at the same lam (accuracy), and the refit's class
    scores for the test items.

    search='float32' picks lam from a float32 eigh (float32_val_path) and
    then makes both fits in float64 by Cholesky at that lam, for large
    sets such as the action-video benchmarks. val_accuracy is then the
    float64 fit's, and val_path the float32 search's.
    """
    if search not in ('float64', 'float32'):
        raise ValueError(f'Unknown search {search!r}.')
    classes = sorted(set(labels[train]))
    Kc = centre_kernel(K, train)
    both = np.concatenate([train, val])
    if search == 'float32':
        val_path = float32_val_path(Kc, train, val, labels, classes, lambdas)
        best = pick_lambda(val_path)
        lam = float(lambdas[best])
        coef, ybar = cholesky_fit(Kc, train, one_hot(labels[train], classes),
                                  lam)
        val_accuracy = accuracy(Kc[np.ix_(val, train)] @ coef + ybar,
                                labels[val], classes)
        accuracy_fit = accuracy(Kc[np.ix_(test, train)] @ coef + ybar,
                                labels[test], classes)
        Kc = centre_kernel(K, both)
        classes = sorted(set(labels[both]))
        coef, ybar = cholesky_fit(Kc, both, one_hot(labels[both], classes),
                                  lam)
        test_scores = Kc[np.ix_(test, both)] @ coef + ybar
    else:
        fit = DualRidgeFit(Kc, train, one_hot(labels[train], classes))
        val_path = [accuracy(fit.predict(val, lam), labels[val], classes)
                    for lam in lambdas]
        best = pick_lambda(val_path)
        lam = float(lambdas[best])
        val_accuracy = val_path[best]
        accuracy_fit = accuracy(fit.predict(test, lam), labels[test],
                                classes)
        classes = sorted(set(labels[both]))
        refit = DualRidgeFit(centre_kernel(K, both), both,
                             one_hot(labels[both], classes))
        test_scores = refit.predict(test, lam)
    return {
        'lam': lam,
        'val_accuracy': val_accuracy,
        'val_path': np.array(val_path),
        'accuracy_fit': accuracy_fit,
        'accuracy': accuracy(test_scores, labels[test], classes),
        'test_scores': test_scores,
        'classes': np.array(classes),
    }


class DualRidgeClassifier(FullFeatureMetric):
    """Class readout of one layer, lam picked on validation items.

    source, target: the fit items (train and validation) and their labels.
    test_source, test_target: the test items and their labels.
    val_index: positions of the validation items inside source.
    groups, test_groups: optional task id per fit item and per test item.
    Each task is fitted and scored on its own and tasks are never pooled
    (for example the 23 SVRT problems).

    The score is the test accuracy of the refit on train + validation at
    the picked lam ('accuracy'). The train-only fit is kept as
    'accuracy_fit'.

    splits: instead of val_index and test items, a dict
    {protocol: 'train' / 'val' / 'test' / 'none' for each item}. source
    then holds every item once and test_source is None; each protocol is
    fitted and scored on its own (for example the three official splits
    of HMDB51), from one kernel over all items. 'score' is then the mean
    test accuracy over the protocols.

    video: normalise video features frame by frame (frame_layer_norm)
    and keep them uncentred, as the video benchmarks do.
    search: 'float64', or 'float32' for large sets (see classify).
    """

    def __init__(self, val_index: Optional[Sequence[int]] = None,
                 groups: Optional[Sequence] = None,
                 test_groups: Optional[Sequence] = None,
                 splits: Optional[Dict[str, Sequence[str]]] = None,
                 video: bool = False, n_frames: Optional[int] = None,
                 search: str = 'float64',
                 lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        if (val_index is None) == (splits is None):
            raise ValueError('Give val_index or splits, not both.')
        self.val_index = None if val_index is None else np.asarray(val_index)
        self.splits = (None if splits is None else
                       {k: np.asarray(v) for k, v in splits.items()})
        self.groups = None if groups is None else np.asarray(groups)
        self.test_groups = (None if test_groups is None
                            else np.asarray(test_groups))
        if (self.groups is None) != (self.test_groups is None):
            raise ValueError('Give both groups and test_groups, or neither.')
        if splits is not None and groups is not None:
            raise ValueError('Give groups or splits, not both.')
        self.video = video
        self.n_frames = n_frames
        self.search = search
        self.lambdas = np.asarray(lambdas, dtype=np.float64)

    def score_task(self, name, K: np.ndarray, labels: np.ndarray,
                   n_fit: int, is_val: np.ndarray) -> Dict:
        """One task. K and labels: its fit items, then its test items."""
        local = np.arange(len(labels))
        train = local[:n_fit][~is_val]
        val = local[:n_fit][is_val]
        test = local[n_fit:]
        if not (len(train) and len(val) and len(test)):
            raise ValueError(f'Task {name!r} needs train, validation and '
                             f'test items ({len(train)}, {len(val)}, '
                             f'{len(test)}).')
        res = classify(K, labels, train, val, test, self.lambdas,
                       self.search)
        res.update(n_train=len(train), n_val=len(val), n_test=len(test))
        return res

    def compute_splits(self, source, target) -> Dict[str, np.ndarray]:
        """Score every protocol of self.splits from one kernel."""
        labels = np.asarray(target).ravel()
        used = np.flatnonzero(np.any([s != 'none'
                                      for s in self.splits.values()], 0))
        if self.video:
            source = frame_layer_norm(source, self.n_frames)
        K = linear_kernel((source, used), centre=not self.video)
        where = np.full(len(labels), -1)
        where[used] = np.arange(len(used))
        results = []
        for name, split in self.splits.items():
            fit_rows = np.flatnonzero((split == 'train') | (split == 'val'))
            test_rows = np.flatnonzero(split == 'test')
            rows = where[np.concatenate([fit_rows, test_rows])]
            results.append(self.score_task(
                name, K[np.ix_(rows, rows)],
                labels[np.concatenate([fit_rows, test_rows])],
                len(fit_rows), split[fit_rows] == 'val'))
        out = self.collect(results, list(self.splits))
        # One number per benchmark: the mean test accuracy over protocols.
        out['score'] = float(np.mean(out['accuracy']))
        return out

    @staticmethod
    def collect(results, names=None) -> Dict[str, np.ndarray]:
        out = {key: np.array([res[key] for res in results])
               for key in ('lam', 'val_accuracy', 'accuracy_fit',
                           'accuracy', 'n_train', 'n_val', 'n_test')}
        if names is not None:
            out['task'] = np.array(names)
        return out

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        if self.splits is not None:
            if test_source is not None:
                raise ValueError('With splits, give every item as source '
                                 'and no test items.')
            return self.compute_splits(source, target)
        if test_source is None or test_target is None:
            raise ValueError('DualRidgeClassifier needs test items.')
        n_fit, n_test = len(source), len(test_source)
        is_val = np.zeros(n_fit, dtype=bool)
        is_val[self.val_index] = True
        labels = np.concatenate([np.asarray(target).ravel(),
                                 np.asarray(test_target).ravel()])
        if self.groups is None:
            groups = np.zeros(n_fit + n_test, dtype=int)
        else:
            groups = np.concatenate([self.groups, self.test_groups])
        names = list(dict.fromkeys(groups))
        if self.video:
            source = frame_layer_norm(source, self.n_frames)
            test_source = frame_layer_norm(test_source, self.n_frames)

        results = []
        for name in names:
            rows = np.flatnonzero(groups == name)
            fit_rows, test_rows = rows[rows < n_fit], rows[rows >= n_fit]
            # One kernel per task, over its fit items then its test items.
            K = linear_kernel((source, fit_rows),
                              (test_source, test_rows - n_fit),
                              centre=not self.video)
            results.append(self.score_task(
                name, K, labels[np.concatenate([fit_rows, test_rows])],
                len(fit_rows), is_val[fit_rows]))
        return self.collect(results,
                            names if self.groups is not None else None)

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        # Task accuracy has no ceiling; scores are returned as they are.
        return self.compute_raw(source, target, test_source, test_target)


class DualRidgeCVClassifier(FullFeatureMetric):
    """Class readout of one layer, lam picked by cross-validation.

    For sets without validation items. Each round holds out a test set,
    picks lam by 5-fold cross-validation on the other items, fits on all
    of them at that lam and scores the test set.

    test_sets: one list of test positions inside source per round (for
    example FMD's 5 rounds of 200 photos). Without test_sets, the round
    is source versus test_source.

    The score ('accuracy') is the mean test accuracy over the rounds;
    every round is kept in 'round_accuracy'.
    """

    def __init__(self, test_sets: Optional[Sequence[Sequence[int]]] = None,
                 n_folds: int = 5, lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        self.test_sets = (None if test_sets is None
                          else [np.asarray(t) for t in test_sets])
        self.n_folds = n_folds
        self.lambdas = np.asarray(lambdas, dtype=np.float64)

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        labels = np.asarray(target).ravel()
        if self.test_sets is None:
            if test_source is None or test_target is None:
                raise ValueError('Give test_sets or test items.')
            K = linear_kernel(source, test_source)
            labels = np.concatenate([labels, np.asarray(test_target).ravel()])
            test_sets = [np.arange(len(source), len(labels))]
        else:
            K = linear_kernel(source)
            test_sets = self.test_sets

        out = {key: [] for key in ('lam', 'cv_accuracy', 'round_accuracy',
                                   'n_train', 'n_test')}
        for test in test_sets:
            train = np.setdiff1d(np.arange(len(labels)), test)
            best, criterion = inner_cv(K[np.ix_(train, train)], labels[train],
                                       'class', self.lambdas, self.n_folds)
            lam = float(self.lambdas[best])
            scores, classes = readout(K, train, test, labels, 'class', lam)
            out['lam'].append(lam)
            out['cv_accuracy'].append(criterion[best] / len(train))
            out['round_accuracy'].append(
                accuracy(scores, labels[test], classes))
            out['n_train'].append(len(train))
            out['n_test'].append(len(test))
        out = {key: np.array(value) for key, value in out.items()}
        out['accuracy'] = float(out['round_accuracy'].mean())
        return out

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        return self.compute_raw(source, target, test_source, test_target)


def unique_in_order(values: Sequence) -> list:
    """Distinct values in order of first appearance."""
    return list(dict.fromkeys(values))


class NumerosityComparison(FullFeatureMetric):
    """Which of two dot pictures has more dots, read out from one layer.

    For Cheng2023Numerosity. source holds the features of every picture,
    target the number of dots in each. items describes the comparison
    trials, one entry per trial:

    * dataset: the trial's dataset (ds1 ... ds5)
    * picture1, picture2: positions of its pictures in source
      (picture2 is -1 when the trial shows one picture)
    * more: the right answer, 0 or 1 (for two pictures, 1 when picture 2
      has more dots)
    * fold: the trial's cross-validation fold
    * error_rate: the share of people who got the trial wrong

    Datasets with two pictures per trial read out the difference of the
    two pictures (pair kernel K22 - K21 - K12 + K11). Single-picture
    datasets read out the picture. Each fold is held out once; lam comes
    from 5-fold cross-validation on the other folds.

    Datasets listed in count_datasets instead fit a readout of the dot
    count over count_pictures (the pictures the dataset shows). Those
    pictures fall into 5 folds; every pair of folds is held out once,
    and each trial is scored by the readout that held out both of its
    pictures. The picture predicted to have more dots is the answer
    (0.5 credit on a tie).

    Per dataset the metric reports the accuracy, the accuracy on trials
    whose pictures the readout never saw (picture_ids gives which
    pictures are the same), and two comparisons with people: the
    Spearman correlation between people's error rate and the readout's
    margin for the wrong answer, and the Pearson correlation between
    the readout's errors and people's error rates.
    """

    def __init__(self, items: Dict[str, Sequence],
                 picture_ids: Sequence[str],
                 count_datasets: Sequence[str] = ('ds3',),
                 count_pictures: Optional[Sequence[int]] = None,
                 n_folds: int = 5, lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        self.items = {key: np.asarray(value) for key, value in items.items()}
        self.picture_ids = np.asarray(picture_ids)
        self.count_datasets = list(count_datasets)
        self.count_pictures = (None if count_pictures is None
                               else np.asarray(count_pictures))
        self.n_folds = n_folds
        self.lambdas = np.asarray(lambdas, dtype=np.float64)

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        G = linear_kernel(source)
        count = np.asarray(target, dtype=np.float64).ravel()
        out = {key: [] for key in (
            'dataset', 'accuracy', 'n_trials', 'n_novel', 'accuracy_novel',
            'rho_error_margin', 'r_error_error', 'n_readouts', 'lams')}
        for dataset in unique_in_order(self.items['dataset']):
            trials = np.flatnonzero(self.items['dataset'] == dataset)
            if dataset in self.count_datasets:
                credit, margin, novel, lams = self._count_trials(
                    G, count, trials)
            else:
                credit, margin, novel, lams = self._class_trials(G, trials)
            if np.isnan(credit).any():
                raise ValueError(f'{dataset}: some trials were never tested.')
            error_rate = self.items['error_rate'][trials].astype(np.float64)
            out['dataset'].append(dataset)
            out['accuracy'].append(float(credit.mean()))
            out['n_trials'].append(len(trials))
            out['n_novel'].append(int(novel.sum()))
            out['accuracy_novel'].append(
                float(credit[novel].mean()) if novel.any() else np.nan)
            out['rho_error_margin'].append(
                stats.spearmanr(error_rate, margin).correlation
                if np.ptp(margin) > 0 else np.nan)
            out['r_error_error'].append(
                stats.pearsonr(1.0 - credit, error_rate)[0]
                if np.ptp(credit) > 0 else np.nan)
            out['n_readouts'].append(len(lams))
            out['lams'].append(np.array(lams))
        # One lam per readout; datasets differ in their number of readouts.
        lams = out.pop('lams')
        out = {key: np.array(value) for key, value in out.items()}
        out['lams'] = lams
        return out

    def _class_trials(self, G, trials):
        p1 = self.items['picture1'][trials].astype(int)
        p2 = self.items['picture2'][trials].astype(int)
        more = self.items['more'][trials].astype(int)
        fold = self.items['fold'][trials].astype(int)
        if (p2 >= 0).all():
            K = (G[np.ix_(p2, p2)] - G[np.ix_(p2, p1)]
                 - G[np.ix_(p1, p2)] + G[np.ix_(p1, p1)])
            pictures = [{self.picture_ids[a], self.picture_ids[b]}
                        for a, b in zip(p1, p2)]
        elif (p2 == -1).all():
            K = G[np.ix_(p1, p1)]
            pictures = [{self.picture_ids[a]} for a in p1]
        else:
            raise ValueError('A dataset mixes one- and two-picture trials.')

        n = len(trials)
        credit, margin = np.full(n, np.nan), np.full(n, np.nan)
        novel = np.zeros(n, bool)
        lams = []
        for f in sorted(set(fold)):
            test, train = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
            best, _ = inner_cv(K[np.ix_(train, train)], more[train], 'class',
                               self.lambdas, self.n_folds)
            lams.append(float(self.lambdas[best]))
            scores, classes = readout(K, train, test, more, 'class', lams[-1])
            if list(classes) != [0, 1]:
                raise ValueError(f'Training folds hold classes {classes}.')
            right = more[test]
            rows = np.arange(len(test))
            credit[test] = (scores.argmax(axis=1) == right).astype(float)
            margin[test] = scores[rows, 1 - right] - scores[rows, right]
            seen = set().union(*[pictures[i] for i in train])
            novel[test] = [not (pictures[i] & seen) for i in test]
        return credit, margin, novel, lams

    def _count_trials(self, G, count, trials):
        if self.count_pictures is None:
            raise ValueError('count_pictures is needed for count datasets.')
        shown = self.count_pictures
        p1 = self.items['picture1'][trials].astype(int)
        p2 = self.items['picture2'][trials].astype(int)
        more = self.items['more'][trials].astype(np.float64)
        picture_folds = np.array_split(
            np.random.RandomState(42).permutation(len(shown)), self.n_folds)
        fold_of = {int(shown[q]): f
                   for f, part in enumerate(picture_folds) for q in part}
        if not set(p1) | set(p2) <= set(fold_of):
            raise ValueError('A count trial uses a picture outside '
                             'count_pictures.')
        fold1 = np.array([fold_of[a] for a in p1])
        fold2 = np.array([fold_of[b] for b in p2])
        low, high = np.minimum(fold1, fold2), np.maximum(fold1, fold2)

        n = len(trials)
        credit, margin = np.full(n, np.nan), np.full(n, np.nan)
        lams = []
        for fa in range(self.n_folds):
            for fb in range(fa, self.n_folds):
                held_out = {int(shown[q]) for q in picture_folds[fa]}
                held_out |= {int(shown[q]) for q in picture_folds[fb]}
                train = np.array([s for s in shown if int(s) not in held_out])
                test = np.array(sorted(held_out))
                best, _ = inner_cv(G[np.ix_(train, train)], count[train],
                                   'value', self.lambdas, self.n_folds)
                lams.append(float(self.lambdas[best]))
                predicted, _ = readout(G, train, test, count, 'value',
                                       lams[-1])
                predicted = dict(zip(test.tolist(), predicted.tolist()))
                for i in np.flatnonzero((low == fa) & (high == fb)):
                    a, b = predicted[int(p1[i])], predicted[int(p2[i])]
                    guess = 1.0 if b > a else (0.0 if b < a else 0.5)
                    credit[i] = 1.0 - abs(guess - more[i])
                    small, large = ((a, b) if count[p1[i]] < count[p2[i]]
                                    else (b, a))
                    margin[i] = small - large
        # The readout never sees a picture it is tested on.
        return credit, margin, np.ones(n, bool), lams

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        return self.compute_raw(source, target)


class OddOneOut(FullFeatureMetric):
    """Odd-one-out choices from the cosine similarity of one layer.

    For THINGS. For each triplet of objects, the readout's choice is the
    object outside the most similar pair (ties share the credit). The
    score is the share of trials on which that matches the person's
    choice. No readout is fitted.

    target gives each row of source its object index; triplets and
    test_triplets list (i, j, odd) object indices, the person's odd one
    last. test_triplets repeat each triplet for many people; there the
    score is averaged over trials within a triplet, then over triplets,
    and the people's own ceiling is the mean share of the most common
    choice.
    """

    def __init__(self, triplets: np.ndarray, test_triplets: np.ndarray,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        self.triplets = np.asarray(triplets, dtype=np.int64)
        self.test_triplets = np.asarray(test_triplets, dtype=np.int64)

    @staticmethod
    def credit(S: np.ndarray, triplets: np.ndarray):
        """Credit per trial (1, 1/2, 1/3 or 0) and whether pairs tied."""
        i, j, k = triplets[:, 0], triplets[:, 1], triplets[:, 2]
        sij, sik, sjk = S[i, j], S[i, k], S[j, k]
        best = np.maximum(np.maximum(sij, sik), sjk)
        n_best = ((sij == best).astype(int) + (sik == best)
                  + (sjk == best))
        return (sij == best) / n_best, n_best > 1

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        index = np.asarray(target).astype(int).ravel()
        if sorted(index) != list(range(len(index))):
            raise ValueError('target must number the objects 0 ... n-1.')
        R = linear_kernel(source, centre=False, float64=True)
        norm = np.diag(R).copy()
        if not (norm > 0).all():
            raise ValueError('An item has all-zero features.')
        S = R / np.sqrt(np.outer(norm, norm))
        order = np.argsort(index)  # row of each object index
        S = S[np.ix_(order, order)]

        credit, tied = self.credit(S, self.triplets)
        test_credit, _ = self.credit(S, self.test_triplets)
        _, group = np.unique(np.sort(self.test_triplets, axis=1), axis=0,
                             return_inverse=True)
        group = group.ravel()
        per_triplet = (np.bincount(group, weights=test_credit)
                       / np.bincount(group))
        people = np.array([
            np.unique(self.test_triplets[group == g, 2],
                      return_counts=True)[1].max() / (group == g).sum()
            for g in range(group.max() + 1)])
        return {
            'agreement': float(credit.mean()),
            'n_trials': len(credit),
            'n_tied': int(tied.sum()),
            'test_agreement': float(per_triplet.mean()),
            'test_agreement_per_trial': float(test_credit.mean()),
            'n_test_trials': len(test_credit),
            'n_test_triplets': len(per_triplet),
            'test_people_ceiling': float(people.mean()),
        }

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        # The people's ceiling is reported next to the score, not divided.
        return self.compute_raw(source, target)


def frame_layer_norm(features, n_frames: Optional[int] = None,
                     eps: float = 1e-8) -> np.ndarray:
    """Normalise each frame's features to mean 0 and variance 1.

    Video features of shape (n_videos, ..., n_units) are normalised over
    the last axis, one frame at a time, after setting NaN to 0 and
    +-inf to +-1e6. With n_frames, flat features (n_videos, n_frames *
    n_units) are first split into frames. Returns float16, as stored.
    """
    x = torch.as_tensor(np.asarray(features))
    if n_frames is not None:
        x = x.reshape(len(x), n_frames, -1)
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e6, neginf=-1e6)
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=eps)
    return x.half().numpy()


def deal_folds(groups: Sequence, n_folds: int, seed: int) -> np.ndarray:
    """Fold number of each item, keeping every group in one fold.

    The distinct groups are sorted, shuffled with the seed and dealt into
    the folds in turn.
    """
    names = np.array(sorted(set(groups)))
    order = np.random.RandomState(seed).permutation(len(names))
    fold_of = {g: k % n_folds for k, g in enumerate(names[order])}
    return np.array([fold_of[g] for g in groups])


def pair_accuracy(scores: np.ndarray, pairs: Sequence,
                  impossible: np.ndarray):
    """Share of pairs whose impossible video scores higher (ties: 1/2).

    Only pairs with both a possible and an impossible video count.
    Returns (accuracy, number of pairs); accuracy is nan without pairs.
    """
    first = {}
    for s, p, y in zip(scores, pairs, impossible):
        first.setdefault((p, y), s)
    diff = np.array([first[(p, 1.0)] - first[(p, 0.0)]
                     for p in sorted(set(pairs))
                     if (p, 1.0) in first and (p, 0.0) in first])
    if not len(diff):
        return np.nan, 0
    return float(((diff > 0) + 0.5 * (diff == 0)).mean()), len(diff)


def area_under_curve(scores: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a positive item outscores a negative one (ties: 1/2)."""
    n1, n0 = int((positive == 1).sum()), int((positive == 0).sum())
    if not (n1 and n0):
        return np.nan
    ranks = stats.rankdata(scores)
    return float((ranks[positive == 1].sum() - n1 * (n1 + 1) / 2)
                 / (n1 * n0))


class DualRidgePairAccuracy(FullFeatureMetric):
    """Possible versus impossible videos, scored on matched pairs.

    For IntPhys 2 and GRASP. A ridge readout (target 1 = impossible,
    0 = possible) is fitted with 5-fold cross-validation over scenes:
    every video of a scene is in the same fold. Inside each training
    part, lam is chosen by a 4-fold split of the training scenes. The
    score is the share of held-out pairs (one possible and one impossible
    video of a scene) where the impossible video gets the higher readout;
    chance is 0.5. Sets without pairs are scored by the area under the
    ROC curve instead. Each condition is scored alone, then all together.

    target: 1 for impossible videos, 0 for possible ones.
    scenes, pairs, conditions: one value per video; pairs may be None.
    n_frames: frames per video when the features come flat (see
    frame_layer_norm).
    """

    def __init__(self, scenes: Sequence, conditions: Sequence,
                 pairs: Optional[Sequence] = None, n_folds: int = 5,
                 n_inner: int = 4, n_frames: Optional[int] = None,
                 seed: int = 42, lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        self.scenes = np.asarray(scenes, dtype=str)
        self.conditions = np.asarray(conditions, dtype=str)
        self.has_pairs = pairs is not None and all(
            str(p) != '' for p in pairs)
        self.pairs = np.asarray(pairs, dtype=str) if self.has_pairs \
            else None
        self.n_folds = n_folds
        self.n_inner = n_inner
        self.n_frames = n_frames
        self.seed = seed
        self.lambdas = np.asarray(lambdas)

    def criterion(self, scores, items, impossible):
        if self.has_pairs:
            return pair_accuracy(scores, self.pairs[items], impossible)[0]
        return area_under_curve(scores, impossible)

    def held_out(self, K, train, test, y):
        """Readout of the test videos at every lam, fitted on train."""
        fit = DualRidgeFit(centre_kernel(K, train), train, y[train, None])
        return np.stack([fit.predict(test, lam)[:, 0]
                         for lam in self.lambdas])

    def cross_validate(self, K, items, y):
        """Held-out readout of every item and the lam of each fold."""
        scenes = self.scenes[items]
        fold = deal_folds(scenes, self.n_folds, self.seed)
        readout = np.full(len(items), np.nan)
        lams = []
        for f in range(self.n_folds):
            train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            inner_fold = deal_folds(scenes[train], self.n_inner,
                                    self.seed + 1 + f)
            inner = np.full((len(self.lambdas), len(train)), np.nan)
            for g in range(self.n_inner):
                inner[:, inner_fold == g] = self.held_out(
                    K, train[inner_fold != g], train[inner_fold == g], y)
            val = [self.criterion(inner[k], items[train], y[train])
                   for k in range(len(self.lambdas))]
            best = pick_lambda(val)
            lams.append(float(self.lambdas[best]))
            readout[test] = self.held_out(K, train, test, y)[best]
        if not np.isfinite(readout).all():
            raise ValueError('Some videos got no held-out readout.')
        return readout, np.array(lams)

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        G = linear_kernel(frame_layer_norm(source, self.n_frames),
                          centre=False)
        impossible = np.asarray(target, dtype=float).ravel()
        out = {k: [] for k in ('condition', 'n_videos', 'n_scenes',
                               'n_pairs', 'pair_accuracy', 'video_accuracy',
                               'video_auc', 'lams')}
        for condition in sorted(set(self.conditions)) + ['all']:
            items = (np.arange(len(G)) if condition == 'all'
                     else np.flatnonzero(self.conditions == condition))
            y = impossible[items]
            readout, lams = self.cross_validate(
                G[np.ix_(items, items)], items, y)
            if self.has_pairs:
                pa, n_pairs = pair_accuracy(readout, self.pairs[items], y)
            else:
                pa, n_pairs = np.nan, 0
            out['condition'].append(condition)
            out['n_videos'].append(len(items))
            out['n_scenes'].append(len(set(self.scenes[items])))
            out['n_pairs'].append(n_pairs)
            out['pair_accuracy'].append(pa)
            out['video_accuracy'].append(
                float(((readout > 0.5) == (y == 1)).mean()))
            out['video_auc'].append(area_under_curve(readout, y))
            out['lams'].append(lams)
        result = {k: np.array(v) for k, v in out.items()}
        # One number per benchmark: all conditions together.
        result['score'] = float(result['pair_accuracy'][-1]
                                if self.has_pairs
                                else result['video_auc'][-1])
        return result

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        return self.compute_raw(source, target)


class DualRidgeRatingCorrelation(FullFeatureMetric):
    """Ratings read out from features, each rating on its own.

    For the McMahon et al. (2023) social-action videos (12 ratings per
    video). Each rating gets its own lam, chosen by 5-fold
    cross-validation inside the training items (smallest summed squared
    error; ties go to the larger lam). One fit on all training items at
    that lam, then the Pearson r (and Spearman rho) between the readout
    and the rating over the test items. Ratings are never pooled.

    target, test_target: one row per item, one column per rating.
    ratings: names of the rating columns.
    video: normalise video features frame by frame (frame_layer_norm)
    and keep them uncentred, as the video benchmarks do.
    """

    def __init__(self, ratings: Optional[Sequence[str]] = None,
                 video: bool = True, n_frames: Optional[int] = None,
                 n_folds: int = 5, seed: int = 42,
                 lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        self.ratings = None if ratings is None else list(ratings)
        self.video = video
        self.n_frames = n_frames
        self.n_folds = n_folds
        self.seed = seed
        self.lambdas = np.asarray(lambdas)

    def cross_validate(self, K, Y):
        """Summed squared error of every lam (rows) and rating (columns)."""
        n = len(K)
        folds = np.array_split(np.random.RandomState(self.seed).permutation(n),
                               self.n_folds)
        error = np.zeros((len(self.lambdas), Y.shape[1]))
        for held_out in folds:
            train = np.setdiff1d(np.arange(n), held_out)
            fit = DualRidgeFit(centre_kernel(K, train), train, Y[train])
            for k, lam in enumerate(self.lambdas):
                residual = fit.predict(held_out, lam) - Y[held_out]
                error[k] += (residual ** 2).sum(axis=0)
        return error

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        if test_source is None:
            raise ValueError('This metric needs test items.')
        n_train, n_test = len(source), len(test_source)
        train_y = np.asarray(target, dtype=np.float64).reshape(n_train, -1)
        test_y = np.asarray(test_target, dtype=np.float64).reshape(n_test, -1)
        if not (np.isfinite(train_y).all() and np.isfinite(test_y).all()):
            raise ValueError('Ratings must be finite.')
        ratings = self.ratings or [str(j) for j in range(train_y.shape[1])]
        features = np.concatenate([np.asarray(source),
                                   np.asarray(test_source)])
        if self.video:
            features = frame_layer_norm(features, self.n_frames)
        G = linear_kernel(features, centre=not self.video)
        train = np.arange(n_train)
        test = n_train + np.arange(n_test)

        error = self.cross_validate(G[np.ix_(train, train)], train_y)
        fit = DualRidgeFit(centre_kernel(G, train), train, train_y)
        out = {k: [] for k in ('lam', 'cv_mse', 'pearson_r', 'spearman_rho',
                               'constant_readout')}
        predictions = np.zeros_like(test_y)
        for j in range(train_y.shape[1]):
            best = pick_lambda(-error[:, j])
            predicted = fit.predict(test, self.lambdas[best])[:, j]
            predictions[:, j] = predicted
            constant = bool(np.ptp(predicted) == 0)
            out['lam'].append(float(self.lambdas[best]))
            out['cv_mse'].append(float(error[best, j] / n_train))
            out['pearson_r'].append(
                np.nan if constant
                else float(stats.pearsonr(predicted, test_y[:, j])[0]))
            out['spearman_rho'].append(
                np.nan if constant
                else float(stats.spearmanr(predicted, test_y[:, j])[0]))
            out['constant_readout'].append(constant)
        result = {k: np.array(v) for k, v in out.items()}
        result['rating'] = np.array(ratings)
        result['test_predictions'] = predictions
        return result

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        return self.compute_raw(source, target, test_source, test_target)
