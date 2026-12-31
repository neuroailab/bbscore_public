"""Ceilings put on the scale of each score kind.

A dataset ceiling is the reliability rho of the scored target (the
bound on R^2). A model that predicts the true signal exactly should
score about 1 after ceiling, whatever form the score is stored in.
"""
import types
import unittest
import warnings

import numpy as np
from sklearn.metrics import r2_score

from data.NSDShared import NSDAssembly
from data.utils import (harmonic_mean_reps, reliability_of_mean,
                        split_half_consistency)
from metrics.base import BaseMetric
from metrics.base_online import OnlineMetric
from metrics.semi_matching import SemiMatchingMetric
from metrics.soft_matching_pairwise import PairwiseSoftMatchingMetric
from metrics.utils import ceiling_for, pearson_correlation_scorer
from metrics.versa import VeRSAMetric


class _Dummy(BaseMetric):
    def compute_raw(self, *args, **kwargs):
        return {}

    def compute(self, *args, **kwargs):
        return {}


def _simulate(n_images=40000, n_units=4, n_reps=3, seed=0):
    """Signal plus repeat noise; target is the repeat mean.

    Returns signal, target, single-trial NCSNR and the true
    reliability of the target per unit.
    """
    rng = np.random.default_rng(seed)
    signal_sd = np.linspace(0.5, 2.0, n_units)
    noise_sd = 1.0
    signal = rng.standard_normal((n_images, n_units)) * signal_sd
    noise = rng.standard_normal((n_images, n_reps, n_units)) * noise_sd
    target = signal + noise.mean(axis=1)
    ncsnr = signal_sd / noise_sd
    rho = signal_sd ** 2 / (signal_sd ** 2 + noise_sd ** 2 / n_reps)
    return signal, target, ncsnr, rho


class TestCeilingFor(unittest.TestCase):

    def test_forms(self):
        rho = np.array([0.25, 0.64, 1.0])
        c = np.sqrt(rho)
        np.testing.assert_allclose(ceiling_for(rho, "r2"), rho)
        np.testing.assert_allclose(ceiling_for(rho, "r"), c)
        np.testing.assert_allclose(ceiling_for(rho, "sb_r"),
                                   2 * c / (1 + c))
        with self.assertRaises(ValueError):
            ceiling_for(rho, "spearman")

    def test_floor(self):
        self.assertGreater(float(ceiling_for(0.0, "r2")), 0.0)


class TestPerfectModel(unittest.TestCase):
    """The true signal scores about 1 after ceiling, for every kind."""

    def setUp(self):
        self.signal, self.target, self.ncsnr, self.rho = _simulate()

    def _scores(self):
        r = np.array([np.corrcoef(self.target[:, i], self.signal[:, i])[0, 1]
                      for i in range(self.target.shape[1])])
        sb = np.array([pearson_correlation_scorer(self.target[:, i],
                                                  self.signal[:, i])
                       for i in range(self.target.shape[1])])
        r2 = r2_score(self.target, self.signal, multioutput="raw_values")
        return r, sb, r2

    def test_base_metric(self):
        _, sb, r2 = self._scores()
        m = _Dummy(ceiling=self.rho.copy())
        np.testing.assert_allclose(m.apply_ceiling(sb, "pearson"), 1,
                                   atol=0.02)
        np.testing.assert_allclose(m.apply_ceiling(r2, "r2"), 1,
                                   atol=0.02)

    def test_plain_r_metric(self):
        r, _, _ = self._scores()
        m = PairwiseSoftMatchingMetric(ceiling=self.rho.copy())
        np.testing.assert_allclose(m.apply_ceiling(r, "pearson"), 1,
                                   atol=0.02)

    def test_pooled_plain_r_metric(self):
        r, _, _ = self._scores()
        m = SemiMatchingMetric(ceiling=self.rho.copy())
        pooled = m.apply_ceiling(np.mean(r), "pearson")
        self.assertAlmostEqual(
            float(pooled),
            float(np.mean(r) / np.mean(np.sqrt(self.rho))), places=6)

    def test_online_metric(self):
        _, sb, r2 = self._scores()
        ns = types.SimpleNamespace(ceiling=self.rho.copy(),
                                   _ceiling_kind=OnlineMetric._ceiling_kind)
        out = OnlineMetric.apply_ceiling(ns, {
            "test_pearson_corr_raw": sb,
            "test_r2_raw": r2,
            "test_accuracy": 0.7,
        })
        np.testing.assert_allclose(out["ceiled_test_pearson_corr_raw"], 1,
                                   atol=0.02)
        np.testing.assert_allclose(out["ceiled_test_r2_raw"], 1, atol=0.02)
        self.assertEqual(out["test_accuracy"], 0.7)
        self.assertNotIn("ceiled_test_accuracy", out)
        np.testing.assert_array_equal(out["test_pearson_corr_raw"], sb)

    def test_nsd_conversion(self):
        rho = NSDAssembly.ncsnr_to_reliability(self.ncsnr, 3)
        np.testing.assert_allclose(rho, self.rho, rtol=1e-12)

    def test_undo_spearman_brown(self):
        # Some voxel datasets store s = 2r/(1+r) of the run-1 vs run-2 r;
        # the single-run reliability is r = s / (2 - s).
        signal, _, _, _ = _simulate(n_reps=1)
        rng = np.random.default_rng(1)
        run1 = signal + rng.standard_normal(signal.shape)
        run2 = signal + rng.standard_normal(signal.shape)
        r12 = np.array([np.corrcoef(run1[:, i], run2[:, i])[0, 1]
                        for i in range(signal.shape[1])])
        s = 2 * r12 / (1 + r12)
        np.testing.assert_allclose(s / (2 - s), r12, rtol=1e-12)
        sd = np.linspace(0.5, 2.0, signal.shape[1])
        np.testing.assert_allclose(r12, sd ** 2 / (sd ** 2 + 1), atol=0.02)


class TestUnevenRepeats(unittest.TestCase):
    """Vinken / Alljoined: repeats vary by image, the target averages
    all of them, the split-half uses an equal subset."""

    def setUp(self):
        rng = np.random.default_rng(2)
        n_img, n_units = 3000, 4
        self.sd = np.linspace(0.3, 1.0, n_units)
        self.counts = rng.integers(5, 30, n_img)
        self.signal = rng.standard_normal((n_img, n_units)) * self.sd
        trials = [self.signal[i] + rng.standard_normal((c, n_units))
                  for i, c in enumerate(self.counts)]
        self.target = np.stack([t.mean(0) for t in trials])
        m = self.counts.min()
        self.reps = np.stack([t[:m] for t in trials], axis=1)
        n_eff = harmonic_mean_reps(self.counts)
        self.true_rho = self.sd ** 2 / (self.sd ** 2 + 1 / n_eff)
        self.n_eff = n_eff

    def test_matches_true_reliability(self):
        rho = reliability_of_mean(self.reps, self.n_eff,
                                  rng=np.random.default_rng(0))
        np.testing.assert_allclose(rho, self.true_rho, atol=0.02)

    def test_perfect_model_r2(self):
        rho = reliability_of_mean(self.reps, self.n_eff,
                                  rng=np.random.default_rng(0))
        r2 = r2_score(self.target, self.signal, multioutput="raw_values")
        np.testing.assert_allclose(r2 / rho, 1, atol=0.05)

    def test_min_reps_alone_is_too_low(self):
        old = split_half_consistency(self.reps,
                                     rng=np.random.default_rng(0))
        self.assertTrue(np.all(old < self.true_rho - 0.02))


class TestMajajHongRepeats(unittest.TestCase):
    """Ceiling built from trial rows: follows the data's neuron order
    and the harmonic repeat count of the full mean."""

    def test_order_and_level(self):
        import xarray as xr
        from data.MajajHong2015 import MajajHong2015Assembly
        rng = np.random.default_rng(3)
        n_img, n_units = 3000, 5
        sd = np.array([1.0, 0.3, 0.6, 0.2, 0.8])
        counts = rng.integers(6, 20, n_img)
        signal = rng.standard_normal((n_img, n_units)) * sd
        img = np.repeat(np.arange(n_img), counts)
        rows = signal[img] + rng.standard_normal((img.size, n_units))
        perm = rng.permutation(img.size)
        assy = xr.DataArray(
            rows[perm], dims=("presentation", "neuroid"),
            coords={"image_id": ("presentation", img[perm])})
        rho = MajajHong2015Assembly._ceiling_from_repeats(assy)
        true = sd ** 2 / (sd ** 2 + 1 / harmonic_mean_reps(counts))
        np.testing.assert_allclose(rho, true, atol=0.02)


class TestLAIONCeiling(unittest.TestCase):
    """Ceiling from the 12-repeat noise ceiling map and the trial
    counts of the scored images."""

    def test_ncsnr_from_12rep_map(self):
        from data.LAIONfMRI import _ncsnr_squared
        s = np.array([0.05, 0.2, 1.0])
        nc = 100 * s / (s + 1 / 12)
        sub = types.SimpleNamespace(
            get_noise_ceiling=lambda desc, roi: nc)
        np.testing.assert_allclose(_ncsnr_squared(sub), s, rtol=1e-9)

    def test_perfect_model_r2(self):
        from data.LAIONfMRI import reliability_of_mean
        rng = np.random.default_rng(4)
        sd = np.array([0.3, 0.6, 1.0])
        for counts in (rng.choice([3, 4, 5], 20000),
                       rng.choice([11, 12], 20000)):
            signal = rng.standard_normal((counts.size, sd.size)) * sd
            noise = rng.standard_normal(signal.shape)
            target = signal + noise / np.sqrt(counts)[:, None]
            rho = reliability_of_mean(sd ** 2, counts)
            r2 = r2_score(target, signal, multioutput="raw_values")
            np.testing.assert_allclose(r2 / rho, 1, atol=0.03)


class TestPerSetCeilings(unittest.TestCase):
    """Soft matching scores several test sets from one plan; each set
    can carry its own ceiling."""

    def test_pairwise(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((140, 6))
        y = x[:, :4] + 0.5 * rng.standard_normal((140, 4))
        sets = {"a": (x[80:110], y[80:110]), "b": (x[110:], y[110:])}
        m = PairwiseSoftMatchingMetric()
        out = m.compute_test_sets(
            x[:80], y[:80], sets,
            ceilings={"a": np.full(4, 0.25), "b": np.full(4, 0.64)})
        for name, c in (("a", 0.5), ("b", 0.8)):
            np.testing.assert_allclose(out[name]["ceiled_pearson"],
                                       out[name]["raw_pearson"] / c)
        self.assertIsNone(m.ceiling)


class TestLeBelHeldOutStory(unittest.TestCase):
    """Train on single-run stories, test on the run mean of the
    repeated story; its ceiling comes from its own runs."""

    def test_perfect_model(self):
        import os
        import tempfile

        import h5py
        from benchmarks.LeBel2023.LeBel2023TRBenchmark import (
            heldout_story_ridge)
        from data.LeBel2023 import LeBel2023TRAssembly, TEST_STORY
        rng = np.random.default_rng(6)
        sd, n_runs = np.array([0.4, 0.6, 1.0]), 10
        x_train = rng.standard_normal((4000, sd.size)) * sd
        y_train = x_train + rng.standard_normal(x_train.shape)
        signal = rng.standard_normal((3000, sd.size)) * sd
        runs = signal + rng.standard_normal((n_runs,) + signal.shape)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{TEST_STORY}.hf5")
            with h5py.File(path, "w") as hf:
                hf["data"] = runs.mean(0)
                hf["individual_repeats"] = runs
            assy = LeBel2023TRAssembly(root_dir=tmp, subjects=["S"])
            rho, keep, per_tr = assy._ceiling_from_repeats(
                [[path]], sd.size)
        true = sd ** 2 / (sd ** 2 + 1 / n_runs)
        np.testing.assert_allclose(rho, true, atol=0.02)
        self.assertEqual(per_tr.shape, (signal.shape[0],))
        out = heldout_story_ridge(
            np.vstack([x_train, signal]),
            np.vstack([y_train, runs.mean(0)]),
            np.r_[np.zeros(len(x_train)), np.ones(len(signal))], 1)
        np.testing.assert_allclose(out["r2"][0] / rho, 1, atol=0.05)
        np.testing.assert_allclose(
            out["pearson"][0] / ceiling_for(rho, "sb_r"), 1, atol=0.03)
        self.assertEqual(out["per_tr_groups"].shape, (len(signal),))


class TestUnknownKind(unittest.TestCase):

    def test_unknown_key_is_nan(self):
        m = _Dummy(ceiling=np.array([0.5, 0.5]))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = m.apply_ceiling(np.array([0.3, 0.4]), "spearman")
        self.assertTrue(np.all(np.isnan(out)))
        self.assertTrue(any("no ceiling form" in str(x.message) for x in w))

    def test_versa_has_no_ceiled_value(self):
        m = VeRSAMetric(ceiling=np.array([0.5, 0.5]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = m.apply_ceiling(np.array([0.3]), "pearson")
        self.assertTrue(np.all(np.isnan(out)))

    def test_no_ceiling_is_identity(self):
        m = _Dummy()
        x = np.array([0.1, 0.2])
        np.testing.assert_array_equal(m.apply_ceiling(x, "anything"), x)


if __name__ == "__main__":
    unittest.main()
