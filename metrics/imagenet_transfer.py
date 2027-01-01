"""An ImageNet class readout, scored on other photo sets.

For ObjectNet and model-vs-human. The readout is fitted on 50,000
ImageNet photos (45,000 train, 5,000 validation; see
dual_ridge_large.large_readout) and is never fitted on the test set. Its
1,000 class scores are mapped onto the test set's classes:

* ObjectNet (Barbu et al., 2019): a photo is right when the top class
  among the 125 ImageNet classes that map to ObjectNet's 113 classes is
  one of the photo's mapped classes. Top-1 over all 1,000 classes is
  reported next to it.
* model-vs-human (Geirhos et al., 2021): each of the 16 categories takes
  the mean score of its ImageNet classes and the top category is the
  decision. Per subset (never pooled): accuracy, and error consistency
  with people (Geirhos et al., 2020): Cohen's kappa between the model's
  and a person's right / wrong on that person's trials, averaged over
  people. A person whose expected agreement is 1 is skipped and counted.
  On cue-conflict photos whose shape and texture differ, the shape bias
  is shape hits / (shape hits + texture hits), next to the people's.

The headline is the readout fitted on the train photos with lam picked
on the validation photos; the refit on all 50,000 at that lam is
reported with the suffix _refit.
"""
from typing import Dict, Optional, Sequence

import numpy as np

from .dual_ridge import LAMBDAS, FullFeatureMetric
from .dual_ridge_large import fit_kernel, large_readout

TRANSFERS = ('objectnet', 'model_vs_human')
N_CLASSES = 1000
ROUTES = (('', 'test_scores_fit'), ('_refit', 'test_scores'))


def class_set(value: str) -> list:
    """ImageNet class indices of a row, written '294|295|...'."""
    return [int(c) for c in value.split('|')]


def shape_bias(decision, shape, texture):
    """Shape hits / (shape hits + texture hits), and both counts."""
    s = int((decision == shape).sum())
    t = int((decision == texture).sum())
    return (s / (s + t) if s + t else np.nan), s, t


class ImageNetReadoutTransfer(FullFeatureMetric):
    """ImageNet readout of one layer, scored on ObjectNet or model-vs-human.

    source, target: the ImageNet photos and their class index (0-999).
    test_source: the test photos; test_target is not used.
    val_index: positions of the ImageNet validation photos inside source.
    transfer: 'objectnet' or 'model_vs_human'.
    imagenet_classes: per test photo, its ImageNet classes ('294|295').
    classes: per test photo, its ObjectNet class or model-vs-human
    category.
    subsets, textures: per test photo (model-vs-human only); textures is
    the texture category of cue-conflict photos.
    people: model-vs-human only: lists 'subject', 'subset', 'response'
    and 'row' (the test photo of each trial); a response 'na' counts as
    wrong.
    search, float64_device, lambdas: as in DualRidgeLargeReadout.
    """

    def __init__(self, val_index: Sequence[int], transfer: str,
                 imagenet_classes: Sequence[str], classes: Sequence[str],
                 subsets: Optional[Sequence[str]] = None,
                 textures: Optional[Sequence[str]] = None,
                 people: Optional[Dict[str, Sequence]] = None,
                 search: str = 'float64', float64_device: str = 'cpu',
                 lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        if transfer not in TRANSFERS:
            raise ValueError(f'Unknown transfer {transfer!r}; use one of '
                             f'{TRANSFERS}.')
        self.val_index = np.asarray(val_index)
        self.transfer = transfer
        self.imagenet_classes = list(imagenet_classes)
        self.classes = np.asarray(classes)
        self.search = search
        self.float64_device = float64_device
        self.lambdas = np.asarray(lambdas, dtype=np.float64)
        if transfer == 'objectnet':
            self.setup_objectnet()
        else:
            if subsets is None or textures is None or people is None:
                raise ValueError('model_vs_human needs subsets, textures '
                                 'and people.')
            self.setup_model_vs_human(np.asarray(subsets),
                                      np.asarray(textures), people)

    def setup_objectnet(self):
        owner = {}
        for name, value in zip(self.classes, self.imagenet_classes):
            for c in class_set(value):
                if owner.setdefault(c, name) != name:
                    raise ValueError(f'ImageNet class {c} maps to two '
                                     f'ObjectNet classes.')
        self.mapped = np.array(sorted(owner))
        # hit[r, c]: ImageNet class c is one of photo r's mapped classes.
        self.hit = np.zeros((len(self.classes), N_CLASSES), dtype=bool)
        for r, value in enumerate(self.imagenet_classes):
            self.hit[r, class_set(value)] = True

    def setup_model_vs_human(self, subsets, textures, people):
        self.categories = sorted(set(self.classes))
        columns = {}
        for name, value in zip(self.classes, self.imagenet_classes):
            if columns.setdefault(name, value) != value:
                raise ValueError(f'{name}: two ImageNet class maps.')
        self.category_columns = [class_set(columns[c])
                                 for c in self.categories]
        self.subsets = subsets
        self.textures = textures
        cue = subsets == 'cue-conflict'
        if not set(textures[cue]) <= set(self.categories):
            raise ValueError('A cue-conflict texture is not a category.')
        self.shape_rows = np.flatnonzero(cue & (textures != self.classes))
        self.people = {key: np.asarray(value)
                       for key, value in people.items()}
        rows = self.people['row'].astype(int)
        self.people['row'] = rows
        if not (self.people['subset'] == subsets[rows]).all():
            raise ValueError("people's subsets differ from their photos'.")
        if not set(self.people['response']) <= set(self.categories) | {'na'}:
            raise ValueError('A people response is not a category or na.')
        self.people_right = self.people['response'] == self.classes[rows]
        on_shape = np.isin(rows, self.shape_rows)
        self.people_shape_bias = shape_bias(
            self.people['response'][on_shape], self.classes[rows[on_shape]],
            textures[rows[on_shape]])[0]

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict[str, np.ndarray]:
        if test_source is None:
            raise ValueError('ImageNetReadoutTransfer needs test photos.')
        n_fit, n_test = len(source), len(test_source)
        if n_test != len(self.classes):
            raise ValueError(f'{n_test} test photos, but settings for '
                             f'{len(self.classes)}.')
        is_val = np.zeros(n_fit, dtype=bool)
        is_val[self.val_index] = True
        train, val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        labels = np.asarray(target).astype(int).ravel()
        # The test photos have no ImageNet label; -1 is never a class.
        labels = np.concatenate([labels, np.full(n_test, -1)])
        K = fit_kernel(source, test_source)
        fit = large_readout(K, labels, train, val, n_fit + np.arange(n_test),
                            'class', None, self.search, self.float64_device,
                            self.lambdas)
        del K
        classes = np.array([int(c) for c in fit['classes']])
        if sorted(classes) != list(range(N_CLASSES)):
            raise ValueError('The ImageNet readout needs all 1,000 classes '
                             'in its train photos.')
        column = np.empty(N_CLASSES, dtype=int)
        column[classes] = np.arange(N_CLASSES)
        out = {'lam': fit['lam'], 'lam_refit': fit['lam_refit'],
               'imagenet_val_accuracy': fit['val_score'],
               'val_path': fit['val_path'],
               'n_failed_lams': fit['n_failed_lams'],
               'n_train': len(train), 'n_val': len(val), 'n_test': n_test}
        for suffix, key in ROUTES:
            # Score columns in ImageNet class order.
            scores = fit[key][:, column]
            if self.transfer == 'objectnet':
                out.update(self.score_objectnet(scores, suffix))
            else:
                out.update(self.score_model_vs_human(scores, suffix))
        return out

    def score_objectnet(self, scores: np.ndarray, suffix: str) -> Dict:
        rows = np.arange(len(scores))
        top_mapped = self.mapped[scores[:, self.mapped].argmax(axis=1)]
        top_all = scores.argmax(axis=1)
        out = {'accuracy' + suffix: float(self.hit[rows, top_mapped].mean()),
               'accuracy_all_classes' + suffix:
                   float(self.hit[rows, top_all].mean())}
        if not suffix:
            out['top_class'] = top_mapped.astype(np.int16)
            out['n_mapped_classes'] = len(self.mapped)
        return out

    def score_model_vs_human(self, scores: np.ndarray, suffix: str) -> Dict:
        per_category = np.stack([scores[:, c].mean(axis=1)
                                 for c in self.category_columns], axis=1)
        pick = per_category.argmax(axis=1)
        decision = np.asarray(self.categories)[pick]
        names = sorted(set(self.subsets))
        out = {key: [] for key in ('accuracy', 'error_consistency',
                                   'n_people', 'n_people_skipped')}
        for subset in names:
            rows = np.flatnonzero(self.subsets == subset)
            kappa, n_people, n_skipped = self.error_consistency(subset,
                                                                decision)
            out['accuracy'].append(
                float((decision[rows] == self.classes[rows]).mean()))
            out['error_consistency'].append(kappa)
            out['n_people'].append(n_people)
            out['n_people_skipped'].append(n_skipped)
        out = {key + suffix: np.array(value) for key, value in out.items()}
        rows = self.shape_rows
        bias, shape_hits, texture_hits = shape_bias(
            decision[rows], self.classes[rows], self.textures[rows])
        out['shape_bias' + suffix] = bias
        if not suffix:
            out.update(subset=np.array(names), n_photos=np.array(
                [int((self.subsets == s).sum()) for s in names]),
                decision=pick.astype(np.int8), shape_hits=shape_hits,
                texture_hits=texture_hits, n_shape_bias=len(rows),
                people_shape_bias=self.people_shape_bias)
        return out

    def error_consistency(self, subset: str, decision: np.ndarray):
        """Mean kappa over the subset's people, people used and skipped."""
        kappas, skipped = [], 0
        in_subset = self.people['subset'] == subset
        for subject in sorted(set(self.people['subject'][in_subset])):
            trials = np.flatnonzero(
                in_subset & (self.people['subject'] == subject))
            rows = self.people['row'][trials]
            model_right = decision[rows] == self.classes[rows]
            person_right = self.people_right[trials]
            pm, ph = model_right.mean(), person_right.mean()
            expected = pm * ph + (1 - pm) * (1 - ph)
            if expected == 1:
                skipped += 1
                continue
            kappas.append(((model_right == person_right).mean() - expected)
                          / (1 - expected))
        return ((float(np.mean(kappas)) if kappas else np.nan),
                len(kappas), skipped)

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict[str, np.ndarray]:
        # Task scores have no ceiling; they are returned as they are.
        return self.compute_raw(source, target, test_source, test_target)
