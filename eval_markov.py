#!/usr/bin/env python3
import os
import subprocess
import pickle
import argparse

# ——— parse outer-script CLI ———
parser = argparse.ArgumentParser(
    description="Wrapper to run run.py over TVSD Temporal (Markov/History) benchmarks."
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

# ——— Generate TVSD Temporal Benchmark List ———
# This logic matches benchmarks/TVSDBenchmark_temporal.py
monkeys = ['monkeyF', 'monkeyN']
timebins = list(range(25, 200, 10))

temporal_benchmarks = []

for m in monkeys:
    # 1. Pooled Markov (Stationary Propagator)
    pooled_name = f"TVSD_PooledMarkov_{m}_Full"
    temporal_benchmarks.append(pooled_name)

    # 2. Per-Timepoint Benchmarks
    for i in range(len(timebins) - 1):
        t_current = timebins[i]
        t_next = timebins[i+1]

        # A. Markov (t -> t+1)
        # Example: TVSD_Markov_monkeyF_Full_25ms_to_35ms
        markov_name = f"TVSD_Markov_{m}_Full_{t_current}ms_to_{t_next}ms"
        temporal_benchmarks.append(markov_name)

        # B. History (0..t -> t+1)
        # Example: TVSD_History_monkeyF_Full_to_35ms
        hist_name = f"TVSD_History_{m}_Full_to_{t_next}ms"
        temporal_benchmarks.append(hist_name)

print(f"Generated {len(temporal_benchmarks)} TVSD Temporal benchmarks to run.")

# Define experiment configuration
experiments = [
    {
        "model_layer_pairs": [
            ("None", "")  # Neural-to-Neural requires no model
        ],
        "benchmarks": temporal_benchmarks,
        "metrics": ["ridge"]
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
            # AssemblyBenchmarkScorer (model="None") saves as "{BenchmarkName}.pkl"
            if model == "None":
                filename = f"{benchmark}.pkl"
            else:
                filename = f"{model}_{layer}_{benchmark}.pkl"

            output_file = os.path.join(output_dir, filename)

            # Check existing metrics
            metrics_to_run = list(all_metrics)
            if os.path.exists(output_file):
                try:
                    with open(output_file, "rb") as f:
                        prev = pickle.load(f)

                    raw = prev.get("metrics", {})
                    if isinstance(raw, dict):
                        metrics_dicts = [raw]
                    elif isinstance(raw, list):
                        metrics_dicts = raw
                    else:
                        metrics_dicts = []

                    done = set()
                    for md in metrics_dicts:
                        if isinstance(md, dict):
                            done.update(md.keys())

                    missing = []
                    for m in all_metrics:
                        syn_set = metric_synonyms.get(m, {m})
                        if not done.intersection(syn_set):
                            missing.append(m)

                    if not missing:
                        print(f"Skipping {filename}: all metrics present.")
                        continue

                    print(f"Resuming {filename}: running missing {missing}")
                    metrics_to_run = missing

                except Exception as e:
                    print(
                        f"Warning: could not load existing results, overwriting: {e}")

            # Prepare debug args
            debug_arg = ["--debug"] if args.debug else []
            if args.random_projection:
                debug_arg += ["--random-projection", args.random_projection]

            # Build command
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

            if r.returncode != 0:
                print(f"FAIL (Return Code {r.returncode}): {' '.join(cmd)}")
            elif not os.path.exists(output_file):
                print(
                    f"FAIL (File Missing): Output file was not created: {output_file}")
