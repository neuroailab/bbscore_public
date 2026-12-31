#!/usr/bin/env python3
"""Extract features ONCE per model x layer, then run metrics
on every region of NSD / BMD / FZ / MH / TVSD / THINGS-fMRI.

Usage:
    # all 3 metrics (default)
    python -u run_multi_bench.py --model qwen2vl_2b --layer blocks.0

    # cka only (skips train extraction when test set exists)
    python -u run_multi_bench.py --model alexnet_trained --layer features.4 \
        --metrics cka --families NSD FZ MH TVSD

Saves pkls to $RESULTS_PATH/results/ (or $SCIKIT_LEARN_DATA/results/).
Each metric is appended to the existing pkl with its own timestamp.
"""
import argparse
import datetime
import gc
import os
import pickle
import sys

import numpy as np
import torch
from sklearn.datasets import get_data_home
from torch.utils.data import DataLoader

from data.utils import custom_collate
from extractor_wrapper import FeatureExtractor
from metrics import METRICS
from metrics.cka import _gram_gpu, cka_from_grams
from models import get_model_class_and_id

# ── Benchmark families ──────────────────────────────────────────────


def _nsd_family():
    from data.NSDShared import (
        NSDStimulusSet,
        NSDAssemblyV1, NSDAssemblyV1d, NSDAssemblyV1v,
        NSDAssemblyV2, NSDAssemblyV2d, NSDAssemblyV2v,
        NSDAssemblyV3, NSDAssemblyV3d, NSDAssemblyV3v,
        NSDAssemblyV4,
        NSDAssemblyLateral, NSDAssemblyVentral, NSDAssemblyParietal,
        NSDAssemblyHighLateral, NSDAssemblyHighVentral, NSDAssemblyHighParietal,
        NSDAssemblyMidLateral, NSDAssemblyMidVentral, NSDAssemblyMidParietal,
    )
    regions = [
        ("NSDV1Shared", NSDAssemblyV1, {}, None),
        ("NSDV1dShared", NSDAssemblyV1d, {}, None),
        ("NSDV1vShared", NSDAssemblyV1v, {}, None),
        ("NSDV2Shared", NSDAssemblyV2, {}, None),
        ("NSDV2dShared", NSDAssemblyV2d, {}, None),
        ("NSDV2vShared", NSDAssemblyV2v, {}, None),
        ("NSDV3Shared", NSDAssemblyV3, {}, None),
        ("NSDV3dShared", NSDAssemblyV3d, {}, None),
        ("NSDV3vShared", NSDAssemblyV3v, {}, None),
        ("NSDV4Shared", NSDAssemblyV4, {}, None),
        ("NSDLateralShared", NSDAssemblyLateral, {}, None),
        ("NSDVentralShared", NSDAssemblyVentral, {}, None),
        ("NSDParietalShared", NSDAssemblyParietal, {}, None),
        ("NSDHighLateralShared", NSDAssemblyHighLateral, {}, None),
        ("NSDHighVentralShared", NSDAssemblyHighVentral, {}, None),
        ("NSDHighParietalShared", NSDAssemblyHighParietal, {}, None),
        ("NSDMidLateralShared", NSDAssemblyMidLateral, {}, None),
        ("NSDMidVentralShared", NSDAssemblyMidVentral, {}, None),
        ("NSDMidParietalShared", NSDAssemblyMidParietal, {}, None),
    ]
    return NSDStimulusSet, None, regions


def _bmd_family():
    from data.BMD import (
        BMDStimulusTrainSet, BMDStimulusTestSet,
        BMDAssemblyV1, BMDAssemblyV2, BMDAssemblyV3, BMDAssemblyV4,
        BMDAssemblyIPS123, BMDAssemblyIPS0, BMDAssemblyLOC,
        BMDAssemblyPFop, BMDAssembly7AL, BMDAssemblyPFt,
        BMDAssemblyOFA, BMDAssemblyBA2, BMDAssemblyEBA, BMDAssemblyFFA,
        BMDAssemblyMT, BMDAssemblyRSC, BMDAssemblySTS, BMDAssemblyTOS,
        BMDAssemblyV3ab, BMDAssemblyV1d, BMDAssemblyV1v,
        BMDAssemblyV2d, BMDAssemblyV2v, BMDAssemblyV3d, BMDAssemblyV3v,
        BMDAssemblyBMD,
    )
    regions = [
        ("BMD_V1", BMDAssemblyV1, {"train": True}, {"train": False}),
        ("BMD_V2", BMDAssemblyV2, {"train": True}, {"train": False}),
        ("BMD_V3", BMDAssemblyV3, {"train": True}, {"train": False}),
        ("BMD_V4", BMDAssemblyV4, {"train": True}, {"train": False}),
        ("BMD_IPS123", BMDAssemblyIPS123, {"train": True}, {"train": False}),
        ("BMD_IPS0", BMDAssemblyIPS0, {"train": True}, {"train": False}),
        ("BMD_LOC", BMDAssemblyLOC, {"train": True}, {"train": False}),
        ("BMD_PFop", BMDAssemblyPFop, {"train": True}, {"train": False}),
        ("BMD_7AL", BMDAssembly7AL, {"train": True}, {"train": False}),
        ("BMD_PFt", BMDAssemblyPFt, {"train": True}, {"train": False}),
        ("BMD_OFA", BMDAssemblyOFA, {"train": True}, {"train": False}),
        ("BMD_BA2", BMDAssemblyBA2, {"train": True}, {"train": False}),
        ("BMD_EBA", BMDAssemblyEBA, {"train": True}, {"train": False}),
        ("BMD_FFA", BMDAssemblyFFA, {"train": True}, {"train": False}),
        ("BMD_MT", BMDAssemblyMT, {"train": True}, {"train": False}),
        ("BMD_RSC", BMDAssemblyRSC, {"train": True}, {"train": False}),
        ("BMD_STS", BMDAssemblySTS, {"train": True}, {"train": False}),
        ("BMD_TOS", BMDAssemblyTOS, {"train": True}, {"train": False}),
        ("BMD_V3ab", BMDAssemblyV3ab, {"train": True}, {"train": False}),
        ("BMD_V1d", BMDAssemblyV1d, {"train": True}, {"train": False}),
        ("BMD_V1v", BMDAssemblyV1v, {"train": True}, {"train": False}),
        ("BMD_V2d", BMDAssemblyV2d, {"train": True}, {"train": False}),
        ("BMD_V2v", BMDAssemblyV2v, {"train": True}, {"train": False}),
        ("BMD_V3d", BMDAssemblyV3d, {"train": True}, {"train": False}),
        ("BMD_V3v", BMDAssemblyV3v, {"train": True}, {"train": False}),
        ("BMD_BMD", BMDAssemblyBMD, {"train": True}, {"train": False}),
    ]
    return BMDStimulusTrainSet, BMDStimulusTestSet, regions


def _fz_family():
    from data.FreemanZiemba2013 import (
        FreemanZiemba2013StimulusSet,
        FreemanZiemba2013AssemblyV1, FreemanZiemba2013AssemblyV2,
    )
    regions = [
        ("FreemanZiemba2013V1", FreemanZiemba2013AssemblyV1, {}, None),
        ("FreemanZiemba2013V2", FreemanZiemba2013AssemblyV2, {}, None),
    ]
    return FreemanZiemba2013StimulusSet, None, regions


def _mh_family():
    from data.MajajHong2015 import (
        MajajHong2015StimulusSet,
        MajajHong2015AssemblyV4, MajajHong2015AssemblyIT,
    )
    regions = [
        ("MajajHong2015V4", MajajHong2015AssemblyV4, {}, None),
        ("MajajHong2015IT", MajajHong2015AssemblyIT, {}, None),
    ]
    return MajajHong2015StimulusSet, None, regions


def _tvsd_family():
    from data.TVSD import (
        TVSDStimulusTrainSet, TVSDStimulusTestSet,
        TVSDAssemblyV1, TVSDAssemblyV4, TVSDAssemblyIT,
    )
    regions = [
        ("TVSDV1", TVSDAssemblyV1, {"train": True}, {"train": False}),
        ("TVSDV4", TVSDAssemblyV4, {"train": True}, {"train": False}),
        ("TVSDIT", TVSDAssemblyIT, {"train": True}, {"train": False}),
    ]
    return TVSDStimulusTrainSet, TVSDStimulusTestSet, regions


def _things_family():
    return "THINGS_SPECIAL", None, [("THINGSfMRI", None)]


def _laion_family():
    return "LAION_SPECIAL", None, [("LAIONfMRI", None)]


FAMILY_LOADERS = {
    "NSD": _nsd_family,
    "BMD": _bmd_family,
    "FZ": _fz_family,
    "MH": _mh_family,
    "TVSD": _tvsd_family,
    "THINGS": _things_family,
    "LAION": _laion_family,
}

NEEDS_TRAIN = {"kernel_ridge", "soft_matching_pairwise"}
NO_TRAIN = {"cka", "rsa"}


def _get_layer_features(feat_dict, layer):
    if layer in feat_dict:
        return feat_dict[layer]
    compiled = f"_orig_mod.{layer}"
    if compiled in feat_dict:
        return feat_dict[compiled]
    if len(feat_dict) == 1:
        return next(iter(feat_dict.values()))
    raise KeyError(
        f"Layer '{layer}' not in feat_dict keys: {list(feat_dict.keys())}")


def _results_dir():
    base = os.environ.get(
        "RESULTS_PATH",
        os.environ.get("SCIKIT_LEARN_DATA", "."))
    d = os.path.join(base, "results")
    os.makedirs(d, exist_ok=True)
    return d


def _pkl_path(results_dir, model_id, layer, bench_name):
    return os.path.join(
        results_dir, f"{model_id}_{layer}_{bench_name}.pkl")


_FORCE = False  # set by --force: treat every pkl as having no metrics


def _existing_metrics(pkl_path, model_id=None, layer=None,
                      bench_name=None, results_dir=None):
    """Return set of metric keys already present in a pkl.

    Also checks the _orig_mod. alternate: ``_orig_mod.X`` and ``X``
    are the same layer (torch.compile just adds the prefix).  When
    model_id/layer/bench_name/results_dir are provided the alternate
    pkl is checked too; otherwise only pkl_path is checked.
    """
    if _FORCE:
        return set()
    paths = [pkl_path]
    if model_id and layer and bench_name and results_dir:
        if layer.startswith("_orig_mod."):
            bare = layer[len("_orig_mod."):]
            alt = _pkl_path(results_dir, model_id, bare, bench_name)
            if alt != pkl_path:
                paths.append(alt)
        else:
            alt = _pkl_path(results_dir, model_id,
                            f"_orig_mod.{layer}", bench_name)
            if alt != pkl_path:
                paths.append(alt)
    found = set()
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            with open(p, "rb") as f:
                data = pickle.load(f)
        except (pickle.UnpicklingError, EOFError):
            continue
        metrics_list = data.get("metrics", [])
        if isinstance(metrics_list, dict):
            metrics_list = [metrics_list]
        for entry in metrics_list:
            for k in entry:
                if k not in ("timestamp", "aggregation_mode"):
                    found.add(k)
    return found


def _save_pkl(pkl_path, results, ceiling):
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                prev = pickle.load(f)
            prev_metrics = prev.get("metrics", [])
            if isinstance(prev_metrics, dict):
                prev_metrics = [prev_metrics]
            prev_metrics.append(results)
            prev["metrics"] = prev_metrics
            out = prev
        except (pickle.UnpicklingError, EOFError):
            out = {"metrics": [results], "ceiling": ceiling}
    else:
        out = {"metrics": [results], "ceiling": ceiling}
    with open(pkl_path, "wb") as f:
        pickle.dump(out, f)


def _run_things(model_id, layer, metrics_to_run, batch_size, debug,
                results_dir):
    """THINGS-fMRI via the standard pipeline with requested metrics."""
    from benchmarks import BENCHMARK_REGISTRY
    bench_name = "THINGSfMRI"
    pkl = _pkl_path(results_dir, model_id, layer, bench_name)
    existing = _existing_metrics(pkl, model_id, layer, bench_name,
                                 results_dir)
    todo = [m for m in metrics_to_run if m not in existing]
    if not todo:
        print(f"  SKIP {bench_name} (all metrics present)", flush=True)
        return "SKIP"

    bench_class = BENCHMARK_REGISTRY[bench_name]
    pipeline = bench_class(
        model_id, layer, batch_size=batch_size, debug=debug)
    for m in todo:
        if m == "kernel_ridge":
            pipeline.add_metric(m, metric_params={"backend": "gpu"})
        else:
            pipeline.add_metric(m)
    pipeline.run()
    print(f"  OK {bench_name} ({', '.join(todo)})", flush=True)
    return "OK"


def _run_laion(model_id, layer, metrics_to_run, batch_size, debug,
               results_dir):
    """LAION-fMRI via the standard pipeline with requested metrics."""
    from benchmarks import BENCHMARK_REGISTRY
    bench_name = "LAIONfMRI"
    pkl = _pkl_path(results_dir, model_id, layer, bench_name)
    existing = _existing_metrics(pkl, model_id, layer, bench_name,
                                 results_dir)
    todo = [m for m in metrics_to_run if m not in existing]
    if not todo:
        print(f"  SKIP {bench_name} (all metrics present)", flush=True)
        return "SKIP"

    bench_class = BENCHMARK_REGISTRY[bench_name]
    pipeline = bench_class(
        model_id, layer, batch_size=batch_size, debug=debug)
    for m in todo:
        if m == "kernel_ridge":
            pipeline.add_metric(m, metric_params={"backend": "gpu"})
        else:
            pipeline.add_metric(m)
    pipeline.run()
    print(f"  OK {bench_name} ({', '.join(todo)})", flush=True)
    return "OK"


def _free_gpu_pools():
    """Release cupy memory pools and torch cuda cache."""
    gc.collect()
    torch.cuda.empty_cache()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:
        pass


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--layer", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="Recompute metrics even if already in the pkl")
    p.add_argument("--families", nargs="+",
                   default=["NSD", "BMD", "FZ", "MH", "TVSD",
                            "THINGS", "LAION"],
                   help="Which benchmark families to run")
    p.add_argument("--metrics", nargs="+",
                   default=["kernel_ridge", "rsa", "cka"],
                   help="Which metrics to run (default: kernel_ridge rsa cka)")
    a = p.parse_args()
    global _FORCE
    _FORCE = a.force

    need_train = bool(NEEDS_TRAIN & set(a.metrics))
    run_cka = "cka" in a.metrics
    run_kr = "kernel_ridge" in a.metrics
    run_sm = "soft_matching_pairwise" in a.metrics
    run_rsa = "rsa" in a.metrics

    results_dir = _results_dir()
    print(f"[run_multi_bench] model={a.model} layer={a.layer} "
          f"metrics={a.metrics} families={a.families}", flush=True)
    print(f"  results_dir={results_dir}", flush=True)

    model_class, model_id_mapping = get_model_class_and_id(a.model)
    model_instance = model_class()
    model = model_instance.get_model(model_id_mapping)
    preprocess_fn = model_instance.preprocess_fn
    postprocess_fn = getattr(model_instance, "postprocess_fn", None)
    static = getattr(model_instance, "static", True)

    for fam_name in a.families:
        print(f"\n{'='*60}", flush=True)
        print(f"Family: {fam_name}", flush=True)
        print(f"{'='*60}", flush=True)

        if fam_name in ("THINGS", "LAION"):
            model.cpu()
            _free_gpu_pools()
            try:
                handler = (_run_things if fam_name == "THINGS"
                           else _run_laion)
                handler(a.model, a.layer, a.metrics,
                        a.batch_size, a.debug, results_dir)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"\n  {fam_name}: CRASH: {e}", flush=True)
            _free_gpu_pools()
            continue

        loader_fn = FAMILY_LOADERS[fam_name]
        try:
            stim_train_cls, stim_test_cls, regions = loader_fn()

            has_test_split = stim_test_cls is not None

            # What does this family actually still need? This used to be
            # answered per region at line ~463, i.e. after extraction, so the
            # train set was extracted on the strength of the CLI flags alone.
            fam_todo = set()
            for _bn, _ac, _tk, _sk in regions:
                fam_todo |= set(a.metrics) - _existing_metrics(
                    _pkl_path(results_dir, a.model, a.layer, _bn),
                    a.model, a.layer, _bn, results_dir)
            if not fam_todo:
                print(f"  SKIP {fam_name} (all metrics present for every "
                      f"region)", flush=True)
                continue
            # Only consulted under has_test_split below. With no test split the
            # train set is the only data there is and is always extracted.
            need_train_fam = bool(NEEDS_TRAIN & fam_todo)

            extractor = FeatureExtractor(
                model, [a.layer], static=static,
                postprocess_fn=postprocess_fn,
                batch_size=a.batch_size,
                num_workers=8)

            f_train = None
            f_test = None

            if has_test_split:
                stim_test = stim_test_cls(preprocess=preprocess_fn)
                print(f"Extracting test features ({len(stim_test)})...",
                      flush=True)
                feat_test_dict, _ = extractor.extract_features(
                    stim_test, 1.0)
                if not isinstance(feat_test_dict, dict):
                    feat_test_dict = {a.layer: feat_test_dict}
                f_test = _get_layer_features(feat_test_dict, a.layer)

                if need_train_fam:
                    stim_train = stim_train_cls(preprocess=preprocess_fn)
                    print(f"Extracting train features ({len(stim_train)})...",
                          flush=True)
                    feat_train_dict, _ = extractor.extract_features(
                        stim_train, 1.0)
                    if not isinstance(feat_train_dict, dict):
                        feat_train_dict = {a.layer: feat_train_dict}
                    f_train = _get_layer_features(feat_train_dict, a.layer)
            else:
                stim_train = stim_train_cls(preprocess=preprocess_fn)
                print(f"Extracting features ({len(stim_train)})...",
                      flush=True)
                feat_train_dict, _ = extractor.extract_features(
                    stim_train, 1.0)
                if not isinstance(feat_train_dict, dict):
                    feat_train_dict = {a.layer: feat_train_dict}
                f_train = _get_layer_features(feat_train_dict, a.layer)

            if f_train is not None and f_train.ndim > 2:
                f_train = f_train.reshape(f_train.shape[0], -1)
            if f_test is not None and f_test.ndim > 2:
                f_test = f_test.reshape(f_test.shape[0], -1)
            f_cka = f_test if f_test is not None else f_train
            print(f"  features shape: {f_cka.shape}"
                  f"{f', train: {f_train.shape}' if f_train is not None else ''}",
                  flush=True)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n  {fam_name}: CRASH during extraction: {e}",
                  flush=True)
            _free_gpu_pools()
            continue

        # precompute model Gram matrix for CKA (reused across regions)
        gram_model = None
        gram_kk = None
        if run_cka:
            print("  Computing model Gram matrix...", flush=True)
            try:
                cka_features = np.asarray(f_cka, dtype=np.float32)
                cka_features = cka_features - cka_features.mean(0)
                gram_model = _gram_gpu(cka_features)
                gram_kk = (gram_model * gram_model).sum()
                print(f"  Gram matrix: {gram_model.shape}", flush=True)
            except Exception as e:
                # Unguarded before: an OOM here reached <module> and killed
                # the process, losing every family that had not run yet.
                # Degrade to kernel_ridge/rsa for this family instead.
                gram_model, gram_kk = None, None
                _free_gpu_pools()
                print(f"\n  {fam_name}: CRASH during cka gram: {e}",
                      flush=True)

        ok, skip, fail = 0, 0, 0
        for bench_name, asm_class, train_kw, test_kw in regions:
            pkl = _pkl_path(results_dir, a.model, a.layer, bench_name)
            existing = _existing_metrics(pkl, a.model, a.layer,
                                         bench_name, results_dir)
            todo = [m for m in a.metrics if m not in existing]
            if not todo:
                print(f"  SKIP {bench_name} (all metrics present)",
                      flush=True)
                skip += 1
                continue

            try:
                assembly = asm_class()
                asm_data = assembly.get_assembly(**train_kw)
                if len(asm_data) == 3:
                    target_train, ceiling, _ = asm_data
                elif len(asm_data) == 2:
                    target_train, ceiling = asm_data
                else:
                    raise ValueError(
                        f"get_assembly returned {len(asm_data)} values")

                target_test = None
                if test_kw is not None:
                    test_data = assembly.get_assembly(**test_kw)
                    target_test = test_data[0]
            except Exception as e:
                print(f"  FAIL {bench_name}: assembly: {e}", flush=True)
                fail += 1
                continue

            results = {}

            if run_kr and "kernel_ridge" in todo:
                try:
                    metric_kwargs = {"backend": "gpu"}
                    if ceiling is not None:
                        metric_kwargs["ceiling"] = ceiling
                    metric = METRICS["kernel_ridge"](**metric_kwargs)
                    raw = metric.compute(
                        f_train, target_train,
                        test_source=f_test, test_target=target_test)
                    results["kernel_ridge"] = raw
                except Exception as e:
                    print(f"  FAIL {bench_name}: kernel_ridge: {e}",
                          flush=True)

            if run_sm and "soft_matching_pairwise" in todo:
                try:
                    metric_kwargs = {}
                    if ceiling is not None:
                        metric_kwargs["ceiling"] = ceiling
                    metric = METRICS["soft_matching_pairwise"](
                        **metric_kwargs)
                    raw = metric.compute(
                        f_train, target_train,
                        test_source=f_test, test_target=target_test)
                    results["soft_matching_pairwise"] = raw
                    print(f"  {bench_name}: soft_matching_pairwise "
                          f"{raw['final_unceiled_pearson']:.4f}",
                          flush=True)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"  FAIL {bench_name}: soft_matching_pairwise: "
                          f"{e}", flush=True)
                _free_gpu_pools()

            if run_rsa and "rsa" in todo:
                try:
                    metric = METRICS["rsa"]()
                    raw = metric.compute(
                        f_cka, target_train,
                        test_source=f_test, test_target=target_test)
                    results["rsa"] = raw
                except Exception as e:
                    print(f"  FAIL {bench_name}: rsa: {e}", flush=True)

            if run_cka and gram_model is not None and "cka" in todo:
                try:
                    tgt = target_test if target_test is not None else target_train
                    tgt = np.asarray(tgt, dtype=np.float32)
                    tgt = tgt - tgt.mean(0)
                    gram_brain = _gram_gpu(tgt)
                    cka_score = cka_from_grams(
                        gram_model, gram_brain, gram_kk)
                    results["cka"] = {"cka": cka_score}
                except Exception as e:
                    print(f"  WARN {bench_name}: cka: {e}", flush=True)

            if results:
                results["timestamp"] = datetime.datetime.utcnow().isoformat()
                results["aggregation_mode"] = "none"
                _save_pkl(pkl, results, ceiling)
                metrics_done = [k for k in results
                                if k not in ("timestamp", "aggregation_mode")]
                print(f"  OK {bench_name} ({', '.join(metrics_done)})",
                      flush=True)
                ok += 1
            else:
                print(f"  FAIL {bench_name}: all metrics failed", flush=True)
                fail += 1

        print(f"\n  {fam_name}: {ok} OK, {skip} SKIP, {fail} FAIL",
              flush=True)

        del f_train, f_test, f_cka, gram_model
        _free_gpu_pools()

    print("\n[run_multi_bench] done", flush=True)


if __name__ == "__main__":
    main()
