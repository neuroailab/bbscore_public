"""
LAION-fMRI benchmark (shared-pool, whole-brain ridge fit, per-region medians
aggregated post-hoc) — the THINGS-fMRI design applied to LAION-fMRI.

One ridge fit on the full filtered cortex (cross-session NC floor, default
20 % EV); per-region scores are computed by masking the per-voxel pearson / R²
arrays with the ROI columns from the LAION ROI table (every individual ROI the
dataset exposes, plus cross-benchmark groupings: V1, V2, V3, V4, IT, FFA, …).

The result pkl matches the THINGS pkl shape exactly:
    standard metric outputs (kernel_ridge / ridge / rsa / cka)
    'region_medians'      — per ROI: pearson/r2 (ceiled+unceiled), n_voxels
    'whole_brain_medians' — same keys over all kept voxels
    'per_voxel'           — raw_pearson, raw_r2, ceiling, voxel_table
    (rsa additionally yields per-region 'region_scores'; opt-in
    cka_regions yields only those, per-region CKA; opt-in
    soft_matching_regions yields only those, one soft-matching fit per
    region, like the inverse metrics; opt-in
    soft_matching_fullsum_regions is the same with soft_matching_fullsum)

The pkl's top-level 'ceiling' is {"regular": rho, "ood": rho}, one
per test set (LAIONfMRIAssembly.ceiling_for_images).

The per-voxel aggregation + per-region RSA / CKA helpers are imported
from the THINGS-fMRI benchmark — they operate on a generic binary-column
voxel_table, which the LAION ROI table satisfies, so there's nothing to
duplicate.
"""
from __future__ import annotations

import datetime
import os
import pickle
from typing import Dict, List, Optional

import numpy as np

from benchmarks.BBS import BenchmarkScore
from benchmarks import BENCHMARK_REGISTRY
from data.LAIONfMRI import (
    LAIONfMRIStimulusSetTrain,
    LAIONfMRIStimulusSetTestAll,
    LAIONfMRIAssembly,
    LAION_ROIS,
    _split_image_names,
)
# Reuse the THINGS per-region machinery (generic over a binary voxel_table).
# NB: THINGS's own ``_aggregate_regions`` hardwires its module-level
# REPORTED_REGIONS, so we reuse the parameterized ``_voxel_mask`` helper and
# wrap it in a ``regions``-taking aggregator below (so LAION reports LAION ROIs).
from benchmarks.THINGSfMRI.THINGSfMRIBenchmark import (
    _soft_matching_per_region,
    _voxel_mask,
    THINGSRegionCKAMetric,
    THINGSRSAMetric,
)
from metrics.soft_matching_fullsum import FullSumSoftMatchingMetric
from metrics.soft_matching_pairwise import PairwiseSoftMatchingMetric
from metrics.utils import ceiling_for

# Metrics that predict model features FROM brain. These cannot use the
# whole-brain-fit + post-hoc-mask design the forward metrics use, because the
# voxels are the regressors rather than the targets -- see
# LAIONfMRI._inverse_per_region.
INVERSE_METRICS = {"inverse_kernel_ridge", "inverse_ridge"}

# Regions below this many voxels are recorded but not fit: an inverse fit with
# a handful of regressors is not comparable to the NSD region fits (~1000
# voxels) these numbers get read against.
MIN_REGION_VOXELS = 10


# ---------------------------------------------------------------------------
# Region definitions: every individual ROI (1:1) + cross-benchmark groupings.
# ---------------------------------------------------------------------------

# Cross-benchmark aggregates / renames so per-region medians line up with
# TVSD V1/V4/IT, NSD V1-V4, THINGS, etc. Source columns use the dataset's real
# BIDS-clean ROI names; keys are chosen to NOT collide with the individual ROI
# column names (no individual ROI is literally named 'V1', 'V4', 'IT', …).
_CROSS_BENCHMARK_REGIONS: Dict[str, List[str]] = {
    "V1":      ["V1v", "V1d"],
    "V2":      ["V2v", "V2d"],
    "V3":      ["V3v", "V3d"],
    "V4":      ["hV4"],
    "EVC":     ["V1v", "V1d", "V2v", "V2d", "V3v", "V3d"],
    "VO":      ["VO1", "VO2"],
    "LO":      ["LO1", "LO2"],
    "TO":      ["TO1", "TO2"],
    "MTplus":  ["MT", "MST"],
    "FFA":     ["FFA1", "FFA2"],
    "VWFA":    ["VWFA1", "VWFA2"],
    "STS":     ["pSTSfaces", "pSTSwords"],
    "RSC":     ["MPA"],              # medial place area ≈ RSC (approximate)
    "TOS":     ["OPA"],             # occipital place area ≈ TOS (approximate)
    "LOC":     ["lobjects", "vobjects"],
    "EBA_FBA": ["EBA", "FBA"],
    "IT":      ["laionventral"],     # closest TVSD-IT analog (approximate)
}


def _build_region_map(roi_columns) -> Dict[str, List[str]]:
    """Region map for ``_aggregate_regions``: every actual ROI column 1:1,
    plus the cross-benchmark groupings restricted to columns that exist.

    Built from the *actual* voxel_table columns at run time (the assembly
    discovers ROIs per subject) so it adapts to whatever ROIs are present,
    while the import-time default below uses the canonical ``LAION_ROIS``.
    """
    cols = [c for c in roi_columns if c != "subject"]
    colset = set(cols)
    region_map: Dict[str, List[str]] = {c: [c] for c in cols}
    for name, srcs in _CROSS_BENCHMARK_REGIONS.items():
        present = [s for s in srcs if s in colset]
        if present:
            region_map[name] = present
    return region_map


# Import-time default (canonical ROI set); the runtime map is rebuilt from the
# loaded voxel_table so the pkl reports exactly the ROIs the data exposes.
REPORTED_REGIONS: Dict[str, List[str]] = _build_region_map(LAION_ROIS)


def _aggregate_regions(per_voxel_pearson: np.ndarray,
                       per_voxel_r2: np.ndarray,
                       ceiling: np.ndarray,
                       voxel_table,
                       regions: Dict[str, List[str]],
                       pearson_kind: Optional[str] = "sb_r",
                       ) -> Dict[str, Dict[str, float]]:
    """Median per region (and whole-brain) for pearson/r2, ceiled + unceiled.

    Identical math to ``THINGSfMRIBenchmark._aggregate_regions`` (reusing its
    ``_voxel_mask``), but the region set is a *parameter* so LAION reports its
    own ROIs. ``ceiling`` is the reliability (EV fraction, the bound on
    R^2) and ``pearson_kind`` the form of the Pearson scores ("sb_r",
    "r", or None for NaN), so ceiled_pearson = pearson /
    ceiling_for(ceiling, pearson_kind) and ceiled_r2 = r2 / ceiling.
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
    for region, cols in regions.items():
        m = _voxel_mask(voxel_table, cols) & valid
        out[region] = _row(m)
    return out


# ---------------------------------------------------------------------------
# Benchmark class (mirrors THINGSfMRI; LAION assembly + region map)
# ---------------------------------------------------------------------------

class CenteredTHINGSRSAMetric(THINGSRSAMetric):
    """THINGSRSAMetric with each voxel's mean removed.

    The mean removed is each voxel's mean across the scored conditions.

    The RDM method is 'correlation', which already removes each
    condition's mean across voxels. That is the row mean, and it leaves
    a per-voxel additive offset untouched. This class removes the column
    mean, which is the part that otherwise dominates the brain RDM as
    one global dimension.

    The mean is taken over exactly the rows handed to compute(), so scoring the
    regular (224) and ood (371) test sets separately centres each on its own
    conditions -- which is what "across the scored conditions" has to mean for
    the two sets to be interpreted independently.
    """

    @staticmethod
    def _center(t):
        if t is None:
            return None
        return t - t.mean(axis=0, keepdims=True)

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None):
        return super().compute(
            source, self._center(target),
            test_source=test_source,
            test_target=self._center(test_target),
            stratify_on=stratify_on,
        )


class LAIONfMRI(BenchmarkScore):
    """Shared-pool LAION-fMRI benchmark with post-hoc per-region medians.

    Single ridge/RSA fit per (model, layer) over the cross-subject voxel-concat
    (897 training images), then scored on **two** disjoint held-out sets — the
    in-distribution ``regular`` (224) and the ``ood`` (371) test images — and
    both reported in the pkl. Features for the combined 595-image test set are
    extracted once and partitioned back into regular / ood by image id, so the
    extra evaluation costs only a second (cheap) metric pass, not a second
    feature extraction. Produces a THINGS-shaped result pkl per test set (see
    module docstring), under top-level keys ``regular`` and ``ood``.
    """

    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=LAIONfMRIStimulusSetTrain,
            stimulus_test_class=LAIONfMRIStimulusSetTestAll,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=LAIONfMRIAssembly,
            assembly_train_kwargs={"split": "train"},
            assembly_test_kwargs={"split": "test_all"},
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )
        # GLMsingle single-trial betas (HRF already deconvolved) — force
        # delays=[0] like THINGS so kernel_ridge doesn't concatenate unrelated
        # trials as FIR delays or subsample training rows.
        self.metric_params.setdefault(
            "kernel_ridge", {}).update({"delays": [0]})

    def add_metric(self, name, metric_params=None):
        # "rsa_centered" is LAION-local; "cka_regions",
        # "soft_matching_regions" and "soft_matching_fullsum_regions" are
        # shared with THINGS. All are absent from the global METRICS
        # dict, so they must be resolved before super() would KeyError
        # on them.
        local = {"rsa_centered": CenteredTHINGSRSAMetric,
                 "cka_regions": THINGSRegionCKAMetric,
                 "soft_matching_regions": PairwiseSoftMatchingMetric,
                 "soft_matching_fullsum_regions": FullSumSoftMatchingMetric}
        if name in local:
            self.metrics[name] = local[name]
            if metric_params:
                self.metric_params[name] = metric_params
            return
        super().add_metric(name, metric_params)
        # Swap the registered RSA class for the per-region variant.
        if name == "rsa":
            self.metrics[name] = THINGSRSAMetric

    @staticmethod
    def _attach_region_aggregation(mres, ceiling, voxel_table, region_map,
                                   pearson_kind="sb_r"):
        """Add THINGS-identical per-region medians + per-voxel arrays to a
        single metric result dict (in place) and return it.

        pearson_kind is the form of the metric's Pearson scores (see
        _aggregate_regions)."""
        raw_p = mres.get("raw_pearson")
        raw_r = mres.get("raw_r2")
        if raw_p is None or raw_r is None:
            return mres
        per_voxel_p = (raw_p[0] if raw_p.ndim > 1 and raw_p.shape[0] == 1
                       else np.mean(raw_p, axis=0))
        per_voxel_r = (raw_r[0] if raw_r.ndim > 1 and raw_r.shape[0] == 1
                       else np.mean(raw_r, axis=0))
        agg = _aggregate_regions(
            per_voxel_p, per_voxel_r, ceiling, voxel_table,
            regions=region_map, pearson_kind=pearson_kind)
        mres["whole_brain_medians"] = agg["whole_brain"]
        mres["region_medians"] = {
            k: v for k, v in agg.items() if k != "whole_brain"}
        mres["per_voxel"] = {
            "pearson":    per_voxel_p.astype(np.float32),
            "r2":         per_voxel_r.astype(np.float32),
            "ceiling":    ceiling.astype(np.float32),
            "voxel_table": voxel_table.reset_index(drop=True),
        }
        return mres

    @staticmethod
    def _inverse_per_region(metric_class, base_kwargs,
                            features_train, features_test,
                            target_train, target_test, test_rows,
                            ceilings, voxel_table, region_map):
        """Fit an inverse metric separately on each region's voxels.

        The forward path fits whole-brain once and masks the per-voxel score
        arrays afterwards. That is sound only because voxels are the *outputs*
        there. An inverse metric predicts model features from brain, so voxels
        are the *inputs*: one whole-brain fit yields a score per model feature
        with no post-hoc way to attribute it to a region. Each region
        therefore gets its own fit restricted to that region's columns.

        The NSD region benchmarks get this for free -- each NSD benchmark's
        assembly voxel axis already IS one region -- which is why the inverse
        metrics carried no region logic until LAION, where a single assembly
        holds every ROI at once.

        ceilings maps each test set to its per-voxel ceiling.

        Returns {set_name: {"region_scores": {region: mres},
                            "whole_brain": mres}}.
        """
        out: Dict = {}
        for set_name, rows in test_rows.items():
            ceiling = ceilings[set_name]

            def _fit(mask=None):
                kw = dict(base_kwargs)
                if ceiling is not None:
                    kw["ceiling"] = ceiling if mask is None else ceiling[mask]
                tr = target_train if mask is None else target_train[:, mask]
                te = target_test[rows] if mask is None \
                    else target_test[rows][:, mask]
                return metric_class(**kw).compute(
                    features_train, tr,
                    test_source=features_test[rows],
                    test_target=te,
                    stratify_on=None,
                )

            per_region: Dict = {}
            for region, cols in region_map.items():
                mask = _voxel_mask(voxel_table, cols)
                n_vox = int(mask.sum())
                if n_vox < MIN_REGION_VOXELS:
                    per_region[region] = {"n_voxels": n_vox,
                                          "skipped": "too_few_voxels"}
                    continue
                try:
                    mres = _fit(mask)
                except Exception as e:               # one bad ROI must not
                    per_region[region] = {           # kill the other 59
                        "n_voxels": n_vox,
                        "error": f"{type(e).__name__}: {e}"}
                    print(f"[LAIONfMRI] inverse fit failed for region "
                          f"{region!r} ({n_vox} voxels): {e}")
                    continue
                mres["n_voxels"] = n_vox
                per_region[region] = mres
            out[set_name] = {
                "region_scores": per_region,
                "whole_brain": _fit(None),
                "n_regions_fit": sum(
                    1 for v in per_region.values() if "raw_pearson" in v
                    or "final_pearson" in v or "median_pearson" in v),
            }
        return out

    def _process_single_layer_result(self, features_train, features_test,
                                     labels_train, labels_test,
                                     current_layer_name):
        # Re-instantiate the assembly to expose voxel_table after load (the
        # base class makes its own copy internally that we can't reach).
        train_asm = self.assembly_class(**self.assembly_train_kwargs)
        target_train, _, _ = train_asm.get_assembly()

        # Combined held-out test assembly (regular 224 + ood 371 = 595), in the
        # same _split_image_names('test_all') order the test StimulusSet uses,
        # so features_test rows align with target_test rows one-to-one.
        test_asm = self.assembly_class(**self.assembly_test_kwargs)
        target_test, _, _ = test_asm.get_assembly()
        voxel_table = test_asm.voxel_table
        test_names = list(test_asm.image_filenames)

        # Partition combined-test rows into the two eval sets by image id
        # (robust to ordering). Both are disjoint from train → no leakage.
        regular_ids = set(_split_image_names("regular"))
        ood_ids = set(_split_image_names("ood"))
        test_rows = {
            "regular": np.array([n in regular_ids for n in test_names],
                                dtype=bool),
            "ood": np.array([n in ood_ids for n in test_names], dtype=bool),
        }
        for set_name, rows in test_rows.items():
            n_expected = (len(regular_ids) if set_name == "regular"
                          else len(ood_ids))
            if int(rows.sum()) != n_expected:
                raise RuntimeError(
                    f"[LAIONfMRI] {set_name} test set has {int(rows.sum())} "
                    f"rows in the combined assembly, expected {n_expected}.")

        # One ceiling per test set. Regular images were shown about 11
        # times and ood images about 4, so their trial means differ in
        # reliability; each set is ceiled with its own.
        ceilings = {
            set_name: test_asm.ceiling_for_images(
                [n for n, r in zip(test_names, rows) if r])
            for set_name, rows in test_rows.items()}

        # Region map built from the ROIs this data actually exposes (the
        # assembly discovers them per subject), so the pkl reports every
        # available region plus the cross-benchmark groupings.
        region_map = _build_region_map(voxel_table.columns)

        # Score the regular and ood test sets separately. The GPU-heavy feature
        # extraction ran once over the combined 595-image set; here each metric
        # is fit+scored per test set. The fit (train = 897 × V) is repeated but
        # is far cheaper than extraction, and a separate per-voxel correlation
        # is needed per set anyway (mixing them would corrupt both). Each test
        # set carries its own per-region aggregation; both are stored under
        # results[metric] = {"regular": ..., "ood": ...}.
        results: Dict = {}
        for name, metric_class in self.metrics.items():
            base_kwargs = dict(self.metric_params.get(name, {}))
            if name in INVERSE_METRICS:
                results[name] = self._inverse_per_region(
                    metric_class, base_kwargs,
                    features_train, features_test,
                    target_train, target_test, test_rows,
                    ceilings, voxel_table, region_map)
                continue
            if name in ("soft_matching_regions",
                        "soft_matching_fullsum_regions"):
                # One plan per region. soft_matching_regions matches on
                # the training images and scores both test sets;
                # soft_matching_fullsum_regions matches and scores each
                # test set on its own images. See
                # _soft_matching_per_region.
                results[name] = _soft_matching_per_region(
                    base_kwargs, features_train, target_train,
                    {set_name: (features_test[rows], target_test[rows])
                     for set_name, rows in test_rows.items()},
                    ceilings, voxel_table, region_map,
                    min_voxels=MIN_REGION_VOXELS,
                    metric_class=metric_class)
                continue
            # issubclass, not "is": CenteredTHINGSRSAMetric needs the same
            # voxel_table/regions kwargs and an identity test would skip it,
            # leaving the centred arm with no per-region scores.
            if isinstance(metric_class, type) and issubclass(
                    metric_class, (THINGSRSAMetric, THINGSRegionCKAMetric)):
                base_kwargs["voxel_table"] = voxel_table
                base_kwargs["regions"] = region_map
            per_test: Dict = {}
            for set_name, rows in test_rows.items():
                metric_instance = metric_class(
                    **dict(base_kwargs, ceiling=ceilings[set_name]))
                mres = metric_instance.compute(
                    features_train, target_train,
                    test_source=features_test[rows],
                    test_target=target_test[rows],
                    stratify_on=None,
                )
                kind = (metric_instance.score_kind("pearson")
                        if hasattr(metric_instance, "score_kind")
                        else None)
                per_test[set_name] = self._attach_region_aggregation(
                    mres, ceilings[set_name], voxel_table, region_map,
                    pearson_kind=kind)
            results[name] = per_test

        results["timestamp"] = datetime.datetime.utcnow().isoformat()
        results["aggregation_mode"] = self.aggregation_mode

        # Save pkl in the standard BBScore location/format.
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
                merged = {"metrics": prev_metrics, "ceiling": ceilings}
            except Exception as e:
                print(f"[LAIONfMRI] couldn't load existing pkl ({e}); "
                      f"overwriting.")
                merged = {"metrics": [results], "ceiling": ceilings}
        else:
            merged = {"metrics": [results], "ceiling": ceilings}
        if self.aggregation_mode != "none":
            merged["constituent_layers"] = self.layer_names
        with open(results_file, "wb") as f:
            pickle.dump(merged, f)

        return results, ceilings


BENCHMARK_REGISTRY["LAIONfMRI"] = LAIONfMRI
