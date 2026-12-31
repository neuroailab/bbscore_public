#!/usr/bin/env python3
import os
import subprocess
import pickle
import argparse

# ——— parse outer-script CLI ———
parser = argparse.ArgumentParser(
    description="Wrapper to run run.py over TVSD Neural Time Mapping benchmarks."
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
args = parser.parse_args()

# Check if SCIKIT_LEARN_DATA environment variable is set.
if "SCIKIT_LEARN_DATA" not in os.environ:
    datahome = input(
        "SCIKIT_LEARN_DATA environment variable is not set. Please enter datahome directory: "
    )
    os.environ["SCIKIT_LEARN_DATA"] = datahome

# Ensure RESULTS_PATH is set
if "RESULTS_PATH" not in os.environ:
    print("WARNING: RESULTS_PATH is not set. Defaulting to current directory.")
    os.environ["RESULTS_PATH"] = "."

# ——— Generate TVSD Benchmark List ———
# This logic matches benchmarks/TVSDBenchmark_neural.py
monkeys = ['monkeyF', 'monkeyN']
regions = ['V1', 'V4', 'IT']
timebins = list(range(25, 200, 10))  # [25, 35, ..., 195]

tvsd_benchmarks = []

for src_m in monkeys:
    for tgt_m in monkeys:
        for src_r in regions:
            for tgt_r in regions:
                for src_t in timebins:
                    for tgt_t in timebins:
                        # Only map to the future
                        if src_t >= tgt_t:
                            continue

                        # Construct Name
                        # Format: TVSD_{SrcM}_{SrcR}_{SrcT}ms_to_{TgtM}_{TgtR}_{TgtT}ms
                        benchmark_name = (
                            f"TVSD_{src_m}_{src_r}_{src_t}ms_to_"
                            f"{tgt_m}_{tgt_r}_{tgt_t}ms"
                        )
                        tvsd_benchmarks.append(benchmark_name)

print(f"Generated {len(tvsd_benchmarks)} TVSD benchmarks to run.")

# Define experiment configuration
experiments = [
    {
        "model_layer_pairs": [
            ("None", "")  # Neural-to-Neural typically requires no model/layer argument
        ],
        "benchmarks": tvsd_benchmarks,
        "metrics": ["ridge"]  # Standard for neural mapping
    },
]

# Define synonym groups
metric_synonyms = {
    "chunked_ridge": {"chunked_ridge", "ridge"},
}

# Run each experiment configuration
for exp in experiments:
    model_layer_pairs = exp["model_layer_pairs"]
    benchmarks = exp["benchmarks"]
    all_metrics = exp["metrics"]

    for model, layer in model_layer_pairs:
        for benchmark in benchmarks:
            output_dir = os.path.join(os.environ["RESULTS_PATH"], "results")
            os.makedirs(output_dir, exist_ok=True)

            # Construct output filename
            # Logic: AssemblyBenchmarkScorer (used when model="None") saves as "{BenchmarkName}.pkl".
            # Standard BenchmarkScore saves as "{Model}_{Layer}_{BenchmarkName}.pkl".
            if model == "None":
                filename = f"{benchmark}.pkl"
            else:
                filename = f"{model}_{layer}_{benchmark}.pkl"

            output_file = os.path.join(output_dir, filename)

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

                    # collect all metric‐names seen so far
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
                        f"Warning: could not load existing results, overwriting: {e}"
                    )
                    # leave metrics_to_run as the full list

            # propagate debug flag if outer script was run with --debug
            if args.debug:
                print('⚠️ DEBUG MODE ACTIVATED!')
            debug_arg = ["--debug"] if args.debug else []

            if args.random_projection:
                debug_arg += ["--random-projection", args.random_projection]

            # build and run
            cmd = [
                "python", "run.py",
                "--model",     model,
                "--layer",     layer,
                "--benchmark", benchmark,
                "--metric",    *metrics_to_run,
                "--batch-size", str(32),
                *debug_arg,
            ]

            print("Running:", " ".join(cmd))
            r = subprocess.run(cmd)

            # Check for errors and file existence
            if r.returncode != 0:
                print(f"FAIL (Return Code {r.returncode}): {' '.join(cmd)}")
            elif not os.path.exists(output_file):
                print(
                    f"FAIL (File Missing): Output file was not created: {output_file}")
