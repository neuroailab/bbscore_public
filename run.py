import argparse
import os
import inspect
from typing import List, Union

from benchmarks import BENCHMARK_REGISTRY
from metrics import METRICS, validate_metric_benchmark, get_compatible_metrics
from models import MODEL_REGISTRY


def test_pipeline(
    model_identifier: str,
    layer_name: Union[str, List[str]],
    benchmark_identifier: str,
    metric_names: List[str],
    batch_size: Union[int, List[int]],
    debug: bool,
    use_ridge_smart_memory: bool,
    random_projection: str,
    aggregation_mode: str,
    subsample_features_for_alpha: int = None,
    metric_params: dict = None,
):
    """
    Tests the benchmark pipeline with a given model, layer(s), and benchmark.
    """
    layer_str = layer_name if isinstance(
        layer_name, str) else ", ".join(layer_name)
    print(
        f"Testing with model: {model_identifier}, layer(s): [{layer_str}], "
        f"benchmark: {benchmark_identifier}, aggregation: {aggregation_mode}"
    )

    # 1. Extract Benchmark Class from the Registry
    if benchmark_identifier not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Benchmark identifier '{benchmark_identifier}' not found in registry."
        )
    benchmark_class = BENCHMARK_REGISTRY[benchmark_identifier]

    # 2. Detect Online vs Offline Benchmark
    # We check the Method Resolution Order (MRO) to see if 'OnlineBenchmarkScore' is a parent.
    # This is more robust than signature inspection as subclasses might use **kwargs.
    is_online = any(
        c.__name__ == 'OnlineBenchmarkScore' for c in benchmark_class.__mro__)

    # Fallback: Check signature if MRO check fails (unlikely, but safe)
    if not is_online:
        try:
            init_sig = inspect.signature(benchmark_class)
            if 'dataloader_batch_size' in init_sig.parameters:
                is_online = True
        except ValueError:
            pass

    # Handle Layer Name
    if isinstance(layer_name, list) and len(layer_name) == 1:
        layer_arg = layer_name[0]
    else:
        layer_arg = layer_name

    # Warning for Online benchmarks if multiple layers are passed
    if is_online and isinstance(layer_arg, list):
        print(f"Warning: OnlineBenchmarkScore detected but multiple layers provided: {layer_arg}. "
              "This usually causes errors as OnlineFeatureExtractor expects a single layer string.")

    print(
        f"Instantiating {benchmark_identifier} (Type: {'Online' if is_online else 'Offline'})...")

    if model_identifier != 'None':
        pipeline = benchmark_class(
            model_identifier,
            layer_arg,
            batch_size=batch_size,
            debug=debug
        )
    else:
        pipeline = benchmark_class(debug=debug)
    # 5. Configure Pipeline Options (Conditionals for API differences)

    # Set Aggregation Mode
    if hasattr(pipeline, 'initialize_aggregation'):
        pipeline.initialize_aggregation(aggregation_mode)
        if aggregation_mode != "none":
            print(f"Aggregation mode set to: {aggregation_mode}")
    elif aggregation_mode != "none":
        print(
            f"Warning: Benchmark '{benchmark_identifier}' does not support aggregation. Ignoring mode '{aggregation_mode}'.")

    # Set Memory Optimization
    if hasattr(pipeline, 'use_ridge_smart_memory'):
        pipeline.use_ridge_smart_memory = use_ridge_smart_memory
        if use_ridge_smart_memory:
            print("Ridge smart memory feature is ENABLED.")

    # Set Random Projection
    if hasattr(pipeline, 'initialize_rp'):
        if random_projection:
            pipeline.initialize_rp(random_projection)
            print(f"Using {random_projection} Random Projection.")
    elif random_projection:
        print(
            f"Warning: Benchmark '{benchmark_identifier}' does not support Random Projection. Ignoring.")

    # Set Metric Parameters
    # metric_params must be in {metric_name: {**kwargs}} form so each metric
    # only receives kwargs its __init__ actually accepts.
    # Only metrics whose __init__ accepts subsample_features_for_alpha.
    SUBSAMPLE_ALPHA_METRICS = {"ridge", "chunked_ridge", "temporal_ridge"}
    merged_metric_params: dict = {}
    if metric_params:
        # Allow two input shapes:
        #   A) per-metric: {"ridge": {...}, "rsa": {...}}
        #   B) flat kwargs that the user wants applied to a single metric run.
        # Detect (B) by checking whether the values look like dicts.
        is_per_metric = all(isinstance(v, dict)
                            for v in metric_params.values())
        if is_per_metric:
            merged_metric_params = {k: dict(v)
                                    for k, v in metric_params.items()}
        elif len(metric_names) == 1:
            merged_metric_params = {metric_names[0]: dict(metric_params)}
        else:
            raise ValueError(
                "--metric-params must be {metric_name: {kwargs}} when multiple "
                "metrics are specified. Got flat dict with multiple metrics."
            )

    if subsample_features_for_alpha is not None:
        routed = [m for m in metric_names if m in SUBSAMPLE_ALPHA_METRICS]
        if not routed:
            print(
                f"Warning: --subsample-features-for-alpha set but none of "
                f"{metric_names} accept it (only {sorted(SUBSAMPLE_ALPHA_METRICS)}). Ignoring."
            )
        for m in routed:
            merged_metric_params.setdefault(m, {})[
                "subsample_features_for_alpha"] = subsample_features_for_alpha

    if merged_metric_params:
        if hasattr(pipeline, 'set_metric_params'):
            pipeline.set_metric_params(merged_metric_params)
            print(f"Metric params set: {merged_metric_params}")
        else:
            # Online benchmarks take metric params when each metric is added.
            print("Metric params passed with each metric: "
                  f"{merged_metric_params}")

    # 6. Add Desired Metrics (with compatibility check)
    for metric_name in metric_names:
        if not validate_metric_benchmark(metric_name, benchmark_identifier):
            compatible = get_compatible_metrics(benchmark_identifier)
            print(
                f"Warning: Metric '{metric_name}' may not be compatible "
                f"with benchmark '{benchmark_identifier}'.\n"
                f"  Compatible metrics: {compatible}"
            )
        if hasattr(pipeline, 'set_metric_params'):
            pipeline.add_metric(metric_name)
        else:
            pipeline.add_metric(
                metric_name, merged_metric_params.get(metric_name))

    # 7. Run the Pipeline
    results = pipeline.run()

    print("\n--- Results ---")
    print("Benchmark Results:")

    # Results formatting
    if isinstance(results, dict):
        if 'metrics' in results:
            # Standard single result block (online or offline aggregated)
            # Online usually returns {'metrics': {...}, 'ceiling': ..., ...}
            for key, value in results.items():
                print(f"  {key}: {value}")
        else:
            # Multi-layer offline result (dict of dicts)
            for layer, res in results.items():
                print(f">>> Layer: {layer}")
                if isinstance(res, dict):
                    for key, value in res.items():
                        print(f"  {key}: {value}")
                else:
                    print(f"  {res}")
    else:
        print(results)

    print("Pipeline test completed.")


if __name__ == "__main__":
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(
        description=(
            "Run the BBScore benchmark pipeline with a specified model, layer, "
            "benchmark, and metric."
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default="videomae_base",
        help=f"Model identifier. Available models: {', '.join(MODEL_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--layer",
        type=str,
        nargs="+",
        required=True,
        help="Layer name(s) to extract features from (e.g., 'encoder.layer.11' 'encoder.layer.10')."
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="NSDV1Shared",
        help=f"Benchmark identifier. Available benchmarks: {', '.join(BENCHMARK_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--metric",
        type=str,
        nargs="+",
        default=None,
        help=(f"One or more metric identifiers (default: the benchmark's own "
              f"metric if it names one, otherwise ridge). Available metrics: "
              f"{', '.join(METRICS.keys())}"),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        nargs="+",
        default=[4],
        help="Batch size: N or N N' (e.g. --batch-size 4 10).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode for more detailed logging."
    )
    parser.add_argument(
        "--use-ridge-smart-memory",
        action="store_true",
        help="Enable smart memory estimation for ridge regression.",
    )
    parser.add_argument(
        "--random-projection",
        type=str,
        default=None,
        help="Enable random projection (dense, sparse).",
    )
    parser.add_argument(
        "--aggregation-mode",
        type=str,
        default="none",
        choices=["none", "concatenate", "stack"],
        help="How to combine layers: 'none' (separate), 'concatenate' (feature concat), 'stack' (new dim).",
    )
    parser.add_argument(
        "--subsample-features-for-alpha",
        type=int,
        default=None,
        help="If set, subsample this many features for alpha selection in Ridge metrics. Recommended: 2000-5000.",
    )
    parser.add_argument(
        "--metric-params",
        type=str,
        default=None,
        help=(
            "JSON of per-metric init kwargs, e.g. "
            "'{\"ridge\": {\"subsample_features_for_alpha\": 5000}, "
            "\"online_linear_regressor\": {\"n_epochs\": 50}}'. "
            "A flat dict (e.g. '{\"alphas\": [1,10]}') is only allowed when "
            "exactly one --metric is specified."
        ),
    )

    args = parser.parse_args()

    # Normalize layer argument if single string passed despite nargs
    layers = args.layer
    if isinstance(layers, list) and len(layers) == 1:
        if " " in layers[0]:
            layers = layers[0].split()

    # Parse metric params JSON if provided
    metric_params = None
    if args.metric_params:
        import json
        metric_params = json.loads(args.metric_params)

    metric_names = args.metric
    if metric_names is None:
        # Behavioral benchmarks name the one metric they are scored with.
        benchmark_class = (BENCHMARK_REGISTRY[args.benchmark]
                           if args.benchmark in BENCHMARK_REGISTRY else None)
        metric_names = [getattr(benchmark_class, 'METRIC', '') or 'ridge']
        print(f"Metric: {metric_names[0]}")

    # --- Execute the Pipeline ---
    test_pipeline(
        model_identifier=args.model,
        layer_name=layers,
        benchmark_identifier=args.benchmark,
        metric_names=metric_names,
        batch_size=args.batch_size,
        debug=args.debug,
        use_ridge_smart_memory=args.use_ridge_smart_memory,
        random_projection=args.random_projection,
        aggregation_mode=args.aggregation_mode,
        subsample_features_for_alpha=args.subsample_features_for_alpha,
        metric_params=metric_params,
    )
