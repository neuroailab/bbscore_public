"""
THINGS-fMRI benchmark (single class, whole-brain ridge fit, per-region
medians aggregated post-hoc).

One ridge fit on the full filtered cortex (default
``nc_testset > 20%``); per-region scores are computed by masking the
per-voxel pearson / R² arrays with the appropriate column from the
voxel-metadata TSV (V1, V2, V3, hV4, IT, FFA/PPA/EBA/LOC, …).

The result pkl ends up with:
    standard metric outputs from the configured BBScore metric
        ('raw_pearson', 'ceiled_pearson', 'final_pearson', etc.)
    'region_medians':
        {region: {pearson_unceiled, pearson_ceiled, r2_unceiled,
                  r2_ceiled, n_voxels}}
    'whole_brain_medians': same keys, computed over all kept voxels
    'voxel_table': the per-voxel metadata DataFrame for kept voxels
    rsa also carries 'region_scores': {region: scores over that
        region's voxels, plus n_voxels}
    cka_regions (opt-in) is per-region CKA only, same layout:
        {'region_scores': {region: {cka, n_voxels}}}; the whole-cortex
        number stays with the standard cka metric
    soft_matching_regions (opt-in) is soft_matching_pairwise fit on
        each region's voxels alone: {'region_scores': {region: the
        metric's outputs + n_voxels}, 'n_regions_fit'}; see
        _soft_matching_per_region
    soft_matching_fullsum_regions (opt-in) is the same with
        soft_matching_fullsum (one pass on the test images, full sum)

Comparing across benchmarks (TVSD V1/V4/IT, NSD V1-V4, BMD FFA/PPA/
EBA/LOC, Algonauts whole-brain) is then a per-region pkl-aggregation
step done after all runs land.
"""
from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from benchmarks.BBS import BenchmarkScore
from benchmarks import BENCHMARK_REGISTRY
from data.THINGSfMRI import (
    THINGSfMRIStimulusSetTrain,
    THINGSfMRIStimulusSetTest,
    THINGSfMRIAssembly,
    THINGS_SUBJECTS,
)
from metrics.cka import CKAMetric, _gram_gpu, _max_gpu_features
from metrics.rsa import RSAMetric
from metrics.soft_matching_fullsum import FullSumSoftMatchingMetric
from metrics.soft_matching_pairwise import PairwiseSoftMatchingMetric
from metrics.utils import ceiling_for


# ---------------------------------------------------------------------------
# Region definitions (column names match the OpenNeuro voxel-metadata.tsv)
# ---------------------------------------------------------------------------

# (column-or-list, allowed-values) → if list, OR them all (e.g. FFA = lFFA|rFFA).
# NSD has V1d/V1v subdivisions; THINGS doesn't ship those, we don't fake them.
REPORTED_REGIONS: Dict[str, List[str]] = {
    # --- TVSD-comparable + NSD-comparable retinotopy ---
    "V1":  ["V1"],
    "V2":  ["V2"],
    "V3":  ["V3"],
    "V4":  ["hV4"],
    "V3a": ["V3a"],
    "V3b": ["V3b"],
    "VO1": ["VO1"],
    "VO2": ["VO2"],
    "LO1": ["LO1 (prf)"],
    "LO2": ["LO2 (prf)"],
    "TO1": ["TO1"],
    "TO2": ["TO2"],
    # --- IT (TVSD-comparable) — published column ---
    "IT":  ["IT"],
    # --- BMD-comparable category-selective parcels (left ∪ right) ---
    "FFA": ["lFFA", "rFFA"],
    "PPA": ["lPPA", "rPPA"],
    "EBA": ["lEBA", "rEBA"],
    "LOC": ["lLOC", "rLOC"],
    "OFA": ["lOFA", "rOFA"],
    "STS": ["lSTS", "rSTS"],
    "RSC": ["lRSC", "rRSC"],
    "TOS": ["lTOS", "rTOS"],
}


def _voxel_mask(voxel_table: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """OR a list of binary columns from the voxel table."""
    m = np.zeros(len(voxel_table), dtype=bool)
    for c in cols:
        if c not in voxel_table.columns:
            continue
        m |= (voxel_table[c].values > 0)
    return m


def _per_voxel_pearson(y_true: np.ndarray, y_pred: np.ndarray
                       ) -> np.ndarray:
    """(T, V) → (V,) Pearson r per voxel."""
    yt = y_true - y_true.mean(0, keepdims=True)
    yp = y_pred - y_pred.mean(0, keepdims=True)
    num = (yt * yp).sum(0)
    den = (np.sqrt((yt * yt).sum(0))
           * np.sqrt((yp * yp).sum(0)))
    out = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return out


def _per_voxel_r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """(T, V) → (V,) R² per voxel."""
    ss_res = ((y_true - y_pred) ** 2).sum(0)
    yt_mean = y_true.mean(0, keepdims=True)
    ss_tot = ((y_true - yt_mean) ** 2).sum(0)
    out = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    valid = ss_tot > 1e-12
    out[valid] = 1.0 - ss_res[valid] / ss_tot[valid]
    return out


def _aggregate_regions(per_voxel_pearson: np.ndarray,
                       per_voxel_r2: np.ndarray,
                       ceiling: np.ndarray,
                       voxel_table: pd.DataFrame,
                       pearson_kind: Optional[str] = "sb_r",
                       ) -> Dict[str, Dict[str, float]]:
    """Median per region (and whole-brain) for both metrics, both
    ceiled and unceiled.

    ``ceiling`` is the reliability the assembly returns (EV / 100, the
    bound on R^2). ``pearson_kind`` says which form the Pearson scores
    are in ("sb_r" for 2r/(1+r), as the ridge metrics store it, or
    "r"; None gives NaN). So:
        ceiled_pearson = pearson / ceiling_for(ceiling, pearson_kind)
        ceiled_r2      = r2 / ceiling
    """
    out: Dict[str, Dict[str, float]] = {}
    valid_p = np.isfinite(per_voxel_pearson)
    valid_r = np.isfinite(per_voxel_r2)
    valid = valid_p & valid_r & np.isfinite(ceiling) & (ceiling > 0)

    def _row(mask: np.ndarray) -> Dict[str, float]:
        n = int(mask.sum())
        if n == 0:
            return {"n_voxels": 0}
        rp = per_voxel_pearson[mask]
        rr = per_voxel_r2[mask]
        rho = np.clip(ceiling[mask].astype(np.float64), 1e-6, 1.0)
        return {
            "n_voxels": n,
            "pearson_unceiled": float(np.median(rp)),
            "pearson_ceiled":   (float(np.median(
                rp / ceiling_for(rho, pearson_kind)))
                if pearson_kind else float("nan")),
            "r2_unceiled":      float(np.median(rr)),
            "r2_ceiled":        float(np.median(
                rr / ceiling_for(rho, "r2"))),
        }

    out["whole_brain"] = _row(valid)
    for region, cols in REPORTED_REGIONS.items():
        m = _voxel_mask(voxel_table, cols) & valid
        out[region] = _row(m)
    return out


# ---------------------------------------------------------------------------
# THINGS-specific RSA: whole-cortex RSA + per-region RSA in one pass.
# Registered against the standard "rsa" metric ID so launchers don't change.
# ---------------------------------------------------------------------------

class THINGSRSAMetric(RSAMetric):
    """RSAMetric with per-region scores in addition to whole-cortex.

    Whole-cortex output (``rsa_scores``) is identical to the upstream
    ``RSAMetric``. Each ROI in ``regions`` also gets its own RDM-RDM
    comparison over the voxels in that region.
    """

    def __init__(self, voxel_table: pd.DataFrame,
                 regions: Dict[str, List[str]],
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling=ceiling)
        self._voxel_table = voxel_table
        self._regions = regions

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None):
        whole = super().compute(source, target,
                                test_source=test_source,
                                test_target=test_target,
                                stratify_on=stratify_on)
        src = test_source if test_source is not None else source
        if src.ndim == 3:
            src = src.reshape(src.shape[0], -1)
        tgt = test_target if test_target is not None else target

        nan_row = {"spearman": float("nan"), "corr": float("nan"),
                   "kendall": float("nan"), "cosine": float("nan")}
        region_scores: Dict[str, Dict[str, float]] = {}
        for region, cols in self._regions.items():
            mask = _voxel_mask(self._voxel_table, cols)
            n_vox = int(mask.sum())
            if n_vox < 2:
                region_scores[region] = {**nan_row, "n_voxels": n_vox}
                continue
            try:
                scores = dict(self.compute_raw(src, tgt[:, mask]))
            except Exception:
                scores = dict(nan_row)
            scores["n_voxels"] = n_vox
            region_scores[region] = scores

        whole["region_scores"] = region_scores
        return whole


# ---------------------------------------------------------------------------
# Per-region CKA, opt-in as "cka_regions". Unlike the RSA above it does
# not replace the standard metric: "cka" keeps the whole-cortex score,
# so adding regions to existing pkls needs no whole-cortex recompute.
# ---------------------------------------------------------------------------

def _centered_gram(X: np.ndarray, backend: str = "gpu") -> np.ndarray:
    """Centred linear Gram X Xᵀ, built as ``linear_cka`` builds it.

    Same float32 cast, column centring and (GPU path only) seeded
    feature subsample above ``_max_gpu_features``, so a CKA from two of
    these Grams matches ``linear_cka`` on the same two arrays. Returned
    as float64 on the CPU: the Gram is only n_conditions square.
    """
    X = np.asarray(X, dtype=np.float32)
    gpu = backend == "gpu" and torch.cuda.is_available()
    if gpu:
        max_d = _max_gpu_features(X.shape[0])
        if 0 < max_d < X.shape[1]:
            idx = np.random.RandomState(42).choice(
                X.shape[1], max_d, replace=False)
            idx.sort()
            X = X[:, idx]
    X = X - X.mean(0)
    if gpu:
        try:
            return _gram_gpu(X).double().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    X = X.astype(np.float64)
    return X @ X.T


def _cka_from_grams(K: np.ndarray, L: np.ndarray) -> float:
    den = np.sqrt((K * K).sum() * (L * L).sum())
    return float((K * L).sum() / den) if den > 0 else float("nan")


class THINGSRegionCKAMetric(CKAMetric):
    """Linear CKA per ROI, no whole-cortex score.

    Each ROI in ``regions`` gets the upstream ``CKAMetric`` score
    against the voxels in that region alone, on the test conditions.
    The model's Gram is built once and shared by every region.
    """

    def __init__(self, voxel_table: pd.DataFrame,
                 regions: Dict[str, List[str]],
                 ceiling: Optional[np.ndarray] = None,
                 backend: str = "gpu"):
        super().__init__(backend=backend, ceiling=ceiling)
        self._voxel_table = voxel_table
        self._regions = regions

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None):
        src = test_source if test_source is not None else source
        if src.ndim > 2:
            src = src.reshape(src.shape[0], -1)
        tgt = test_target if test_target is not None else target
        assert src.shape[0] == tgt.shape[0], \
            "number of conditions must match"
        K = _centered_gram(src, self.backend)

        region_scores: Dict[str, Dict[str, float]] = {}
        for region, cols in self._regions.items():
            mask = _voxel_mask(self._voxel_table, cols)
            n_vox = int(mask.sum())
            score = float("nan")
            if n_vox >= 2:
                try:
                    L = _centered_gram(tgt[:, mask], self.backend)
                    score = _cka_from_grams(K, L)
                except Exception as e:
                    print(f"[THINGSRegionCKAMetric] region {region!r} "
                          f"({n_vox} voxels) failed: {e}")
            region_scores[region] = {"cka": score, "n_voxels": n_vox}

        return {"region_scores": region_scores}


def _soft_matching_per_region(metric_kwargs, features_train, target_train,
                              test_sets, ceiling, voxel_table, regions,
                              min_voxels=1,
                              metric_class=PairwiseSoftMatchingMetric):
    """Fit soft matching separately on each region's voxels.

    The forward metrics fit the whole cortex once and mask the per-voxel
    scores afterwards. That is sound because each voxel is predicted on
    its own. A soft-matching plan couples the voxels: each model unit's
    mass is shared out among all target voxels, so the units a voxel is
    matched to, and its score, depend on which other voxels are in the
    problem. Each region therefore gets its own plan, over its own
    voxels, as in the NSD and TVSD region benchmarks, whose assemblies
    each hold one region.

    With PairwiseSoftMatchingMetric the plan depends only on the
    training images, so each region is matched once and scored on every
    set in ``test_sets`` ({name: (test_source, test_target)}). With
    FullSumSoftMatchingMetric each set is matched and scored on its own
    images.

    ``ceiling`` is one per-voxel array for all sets, or a dict giving
    each set its own (LAION: regular and ood images differ in repeats).

    Returns {name: {"region_scores": {region: result},
                    "n_regions_fit": n}}, where result is the metric's
    compute() output plus "n_voxels". Regions with fewer than
    ``min_voxels`` voxels are recorded but not fit.
    """
    per_set: Dict[str, Dict] = {name: {} for name in test_sets}
    for region, cols in regions.items():
        mask = _voxel_mask(voxel_table, cols)
        n_vox = int(mask.sum())
        if n_vox < min_voxels:
            for per_region in per_set.values():
                per_region[region] = {"n_voxels": n_vox,
                                      "skipped": "too_few_voxels"}
            continue
        kw = dict(metric_kwargs)
        set_ceilings = None
        if isinstance(ceiling, dict):
            kw["ceiling"] = None
            set_ceilings = {name: c[mask] for name, c in ceiling.items()}
        else:
            kw["ceiling"] = None if ceiling is None else ceiling[mask]
        res = metric_class(**kw).compute_test_sets(
            features_train, target_train[:, mask],
            {name: (test_source, test_target[:, mask])
             for name, (test_source, test_target) in test_sets.items()},
            ceilings=set_ceilings)
        for name, mres in res.items():
            mres["n_voxels"] = n_vox
            per_set[name][region] = mres
    return {name: {"region_scores": per_region,
                   "n_regions_fit": sum(1 for v in per_region.values()
                                        if "raw_pearson" in v)}
            for name, per_region in per_set.items()}


# ---------------------------------------------------------------------------
# Single Benchmark class
# ---------------------------------------------------------------------------

class THINGSfMRI(BenchmarkScore):
    """Whole-brain THINGS-fMRI benchmark with post-hoc per-region medians.

    Single ridge fit per (model, layer); produces a result pkl that has
    the usual BBScore metric outputs *plus*:
        - 'region_medians' (dict of dicts; see _aggregate_regions)
        - 'whole_brain_medians' (same keys at brain level)
        - 'per_voxel': dict with raw_pearson, raw_r2, ceiling, voxel_table
          (parquet-friendly DataFrame) — for post-hoc aggregation.
    """

    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=THINGSfMRIStimulusSetTrain,
            stimulus_test_class=THINGSfMRIStimulusSetTest,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=THINGSfMRIAssembly,
            assembly_train_kwargs={"split": "train"},
            assembly_test_kwargs={"split": "test"},
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )
        # THINGS-fMRI is single-trial betas (HRF already deconvolved). The
        # kernel_ridge default delays=[0,1,2,3] + subsample_rate=4 is for
        # Algonauts-style TR-by-TR fMRI; here it would concatenate
        # unrelated trials as features and drop 75% of training rows.
        self.metric_params.setdefault(
            "kernel_ridge", {}).update({"delays": [0]})

    def add_metric(self, name, metric_params=None):
        # "cka_regions", "soft_matching_regions" and
        # "soft_matching_fullsum_regions" are absent from the global
        # METRICS dict, so they must be resolved before super() would
        # KeyError on them.
        local = {"cka_regions": THINGSRegionCKAMetric,
                 "soft_matching_regions": PairwiseSoftMatchingMetric,
                 "soft_matching_fullsum_regions": FullSumSoftMatchingMetric}
        if name in local:
            self.metrics[name] = local[name]
            if metric_params:
                self.metric_params[name] = metric_params
            return
        super().add_metric(name, metric_params)
        # Swap the registered RSA class for the THINGS variant, which
        # adds per-region RDM-RDM correlations alongside whole-cortex.
        if name == "rsa":
            self.metrics[name] = THINGSRSAMetric

    def _process_single_layer_result(self, features_train, features_test,
                                     labels_train, labels_test,
                                     current_layer_name):
        # Re-instantiate the assembly here so we have a handle on
        # voxel_table after get_assembly() runs. The base class
        # creates its own internally, but doesn't expose it to us.
        train_asm = self.assembly_class(**self.assembly_train_kwargs)
        target_train, ceiling_train, _ = train_asm.get_assembly()
        if self.stimulus_test is not None:
            test_asm = self.assembly_class(**self.assembly_test_kwargs)
            target_test, ceiling_test, _ = test_asm.get_assembly()
            voxel_table = test_asm.voxel_table  # test ceiling/table
            ceiling = ceiling_test
        else:
            test_asm = None
            target_test = None
            voxel_table = train_asm.voxel_table
            ceiling = ceiling_train

        # Run the configured metrics (kernel ridge, etc.)
        results: Dict = {}
        # Form of each metric's Pearson score, for the ceiled region
        # medians below.
        pearson_kinds: Dict[str, Optional[str]] = {}
        for name, metric_class in self.metrics.items():
            metric_kwargs = dict(self.metric_params.get(name, {}))
            metric_kwargs["ceiling"] = ceiling
            if name in ("soft_matching_regions",
                        "soft_matching_fullsum_regions"):
                if target_test is None:
                    raise ValueError(f"{name} needs the test split")
                results[name] = _soft_matching_per_region(
                    metric_kwargs, features_train, target_train,
                    {"test": (features_test, target_test)},
                    ceiling, voxel_table, REPORTED_REGIONS,
                    metric_class=metric_class)["test"]
                pearson_kinds[name] = metric_class.score_kinds.get(
                    "pearson")
                continue
            if metric_class in (THINGSRSAMetric, THINGSRegionCKAMetric):
                metric_kwargs["voxel_table"] = voxel_table
                metric_kwargs["regions"] = REPORTED_REGIONS
            metric_instance = metric_class(**metric_kwargs)
            pearson_kinds[name] = (
                metric_instance.score_kind("pearson")
                if hasattr(metric_instance, "score_kind") else None)
            results[name] = metric_instance.compute(
                features_train, target_train,
                test_source=features_test,
                test_target=target_test,
                stratify_on=None,
            )

        # ---- post-hoc per-region aggregation -----------------------
        # Pull per-voxel pearson and R² from the configured metric
        # output (KernelRidge stores 'raw_pearson' / 'raw_r2', shape
        # (n_folds, V) where n_folds=1 when a held-out test set is
        # provided). Average across folds (or take the single fold).
        for name, mres in results.items():
            raw_p = mres.get("raw_pearson")
            raw_r = mres.get("raw_r2")
            if raw_p is None or raw_r is None:
                continue
            per_voxel_p = (raw_p[0] if raw_p.ndim > 1 and raw_p.shape[0] == 1
                           else np.mean(raw_p, axis=0))
            per_voxel_r = (raw_r[0] if raw_r.ndim > 1 and raw_r.shape[0] == 1
                           else np.mean(raw_r, axis=0))
            agg = _aggregate_regions(
                per_voxel_p, per_voxel_r, ceiling, voxel_table,
                pearson_kind=pearson_kinds.get(name))
            results[name]["whole_brain_medians"] = agg["whole_brain"]
            results[name]["region_medians"] = {
                k: v for k, v in agg.items() if k != "whole_brain"}
            # raw per-voxel arrays + voxel_table for downstream analysis
            results[name]["per_voxel"] = {
                "pearson":    per_voxel_p.astype(np.float32),
                "r2":         per_voxel_r.astype(np.float32),
                "ceiling":    ceiling.astype(np.float32),
                "voxel_table": voxel_table.reset_index(drop=True),
            }

        # Boilerplate the parent class adds
        import datetime
        results["timestamp"] = datetime.datetime.utcnow().isoformat()
        results["aggregation_mode"] = self.aggregation_mode

        # Save pkl in the standard BBScore location/format
        benchmark_name = self.__class__.__name__
        results_file = os.path.join(
            self.results_dir,
            f"{self.model_identifier}_{current_layer_name}_"
            f"{benchmark_name}.pkl")
        if os.path.exists(results_file):
            try:
                with open(results_file, "rb") as f:
                    prev = pickle.load(f)
                prev_metrics = prev.get("metrics", [])
                if isinstance(prev_metrics, dict):
                    prev_metrics = [prev_metrics]
                prev_metrics.append(results)
                merged = {"metrics": prev_metrics, "ceiling": ceiling}
            except Exception as e:
                print(f"[THINGSfMRI] couldn't load existing pkl ({e}); "
                      f"overwriting.")
                merged = {"metrics": [results], "ceiling": ceiling}
        else:
            merged = {"metrics": [results], "ceiling": ceiling}
        if self.aggregation_mode != "none":
            merged["constituent_layers"] = self.layer_names
        with open(results_file, "wb") as f:
            pickle.dump(merged, f)

        return results, ceiling


BENCHMARK_REGISTRY["THINGSfMRI"] = THINGSfMRI
