#!/usr/bin/env python3
import os
import subprocess
import pickle
import argparse
from collections import defaultdict

# ——— parse outer-script CLI ———
parser = argparse.ArgumentParser(
    description="Wrapper to run run.py over many benchmarks/layers/models."
)
parser.add_argument(
    "--debug",
    action="store_true",
    help="Pass --debug through to run.py to enable debug mode there."
)
parser.add_argument(
    "--random-projection",
    type=str,
    default=None
)
parser.add_argument(
    "--subsample-features-for-alpha",
    type=int,
    default=None,
    help="If set, subsample this many features for alpha selection in Ridge metrics. Recommended: 2000-5000."
)
args = parser.parse_args()

# Check if SCIKIT_LEARN_DATA environment variable is set.
if "SCIKIT_LEARN_DATA" not in os.environ:
    datahome = input(
        "SCIKIT_LEARN_DATA environment variable is not set. Please enter datahome directory: "
    )
    os.environ["SCIKIT_LEARN_DATA"] = datahome

# Ensure RESULTS_PATH is set (defaults to SCIKIT_LEARN_DATA if not present)
if "RESULTS_PATH" not in os.environ:
    os.environ["RESULTS_PATH"] = os.environ["SCIKIT_LEARN_DATA"]

# Define your experiment configurations
# Each entry has a list of (model, layer) tuples that share the same benchmarks and metrics
experiments = [
    {
        "model_layer_pairs":
        [
            ("dinov2_large", "_orig_mod.encoder.layer.5"),
            ("dionv2_large", "_orig_mod.encoder.layer.11"),
            ("dinov2_large", "_orig_mod.encoder.layer.15")

        ],
        "benchmarks": [
            "TVSDV110msBins", "TVSDV410msBins", "TVSDIT10msBins"
        ],
        "metrics": ["temporal_ridge"]
    },
]

# Define synonym groups so that rsa ⇔ stream_rsa and ridge ⇔ chunked_ridge are treated the same
metric_synonyms = {
    "chunked_ridge": {"chunked_ridge", "ridge"},
}


def build_cmd(model, layer, benchmark, metrics_to_run, rp_override=None):
    """
    Build the command to run run.py, optionally overriding random projection.
    rp_override:
      - None: use args.random_projection (pass-through)
      - str: force that value (e.g., "sparse") for this run
    """
    # propagate debug flag if outer script was run with --debug
    if args.debug:
        print("⚠️ DEBUG MODE ACTIVATED!")
    extra_args = ["--debug"] if args.debug else []

    # choose random projection: override (for retry) > CLI passthrough > none
    rp = rp_override if rp_override is not None else args.random_projection
    if rp:
        extra_args += ["--random-projection", rp]

    if args.subsample_features_for_alpha:
        extra_args += ["--subsample-features-for-alpha",
                       str(args.subsample_features_for_alpha)]

    cmd = [
        "python", "run.py",
        "--model", model,
        "--layer", layer,
        "--benchmark", benchmark,
        "--metric", *metrics_to_run,
        "--batch-size", "4",
        *extra_args,
    ]
    return cmd


# Run each experiment configuration
for exp in experiments:
    model_layer_pairs = exp["model_layer_pairs"]
    benchmarks = exp["benchmarks"]
    all_metrics = exp["metrics"]

    for model, layer in model_layer_pairs:
        for benchmark in benchmarks:
            output_dir = os.path.join(os.environ["RESULTS_PATH"], "results")
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(
                output_dir, f"{model}_{layer}_{benchmark}.pkl")

            # start with the full set of metrics we might run
            metrics_to_run = list(all_metrics)

            if os.path.exists(output_file):
                try:
                    with open(output_file, "rb") as f:
                        prev = pickle.load(f)

                    raw = prev.get("metrics", {})
                    # normalize into a list of dicts
                    if isinstance(raw, dict):
                        metrics_dicts = [raw]
                    elif isinstance(raw, list):
                        metrics_dicts = raw
                    else:
                        metrics_dicts = []

                    # collect all metric-names seen so far
                    done = set()
                    for md in metrics_dicts:
                        if isinstance(md, dict):
                            done.update(md.keys())

                    # figure out which are still missing, considering synonyms
                    missing = []
                    for m in all_metrics:
                        syn_set = metric_synonyms.get(m, {m})
                        # if none of the synonyms have been done, schedule it
                        if not done.intersection(syn_set):
                            missing.append(m)

                    if not missing:
                        print(
                            f"Skipping {output_file}: all metrics already present "
                            f"({', '.join(sorted(done))})"
                        )
                        continue

                    print(
                        f"{output_file} has {', '.join(sorted(done))}; "
                        f"running only missing: {', '.join(missing)}"
                    )
                    metrics_to_run = missing

                except Exception as e:
                    print(
                        f"Warning: could not load existing results, overwriting: {e}")
                    # leave metrics_to_run as the full list

            # ---- normal run ----
            cmd = build_cmd(model, layer, benchmark, metrics_to_run)
            print("Running:", " ".join(cmd))
            r = subprocess.run(cmd)

            if r.returncode:
                print("FAIL:", " ".join(cmd))

                # ---- retry once with sparse random projection ----
                # Don't retry if the original run already used sparse
                if args.random_projection != "sparse":
                    cmd_retry = build_cmd(
                        model, layer, benchmark, metrics_to_run, rp_override="sparse"
                    )
                    print("Retrying with sparse random projection:",
                          " ".join(cmd_retry))
                    r2 = subprocess.run(cmd_retry)
                    if r2.returncode:
                        print("STILL FAIL:", " ".join(cmd_retry))
