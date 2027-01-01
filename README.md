# BBScore: Neural Benchmarking Framework

BBScore is a framework for benchmarking deep learning models against neural data (fMRI, electrophysiology) and behavioral tasks (classification, intuitive physics, social ratings, odd-one-out choices). It handles model loading, stimulus preprocessing, feature extraction, and comparison with the data.

- **Simple Notebook For Loading Data and Plotting**
  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14T5IuhZJ6PZaOvhpUMH-uIFGrzyVb7Wt?usp=sharing)

- **Data Analysis Notebook (By Josh Wilson)**
  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Hwkro4UnmqsXWso6MEz25P1b3a0RWpbg?usp=sharing)

Using a coding agent, or running on a Stanford cluster? See `agent_guide.md`.

## Quick Start

### 1. Check Your System

Before installing, check if your machine can run BBScore:

```bash
python check_system.py --quick
```

For a detailed check with a specific configuration:
```bash
python check_system.py --model resnet50 --benchmark TVSDV1 --metric ridge
```

### 2. Install (Recommended: Use the Install Script)

```bash
# Make the script executable
chmod +x install.sh

# Run the interactive installer (recommended for students)
./install.sh
```

The installer features:
- **Interactive setup wizard** with arrow-key navigation
- **Tab completion** for directory paths
- **Auto-detection** of GPU (NVIDIA CUDA / Apple Silicon MPS)
- **Automatic conda/miniconda** installation if needed

**Quick install** (skip wizard, use defaults):
```bash
./install.sh --quick              # Auto-detect GPU
./install.sh --quick --cpu-only   # Force CPU-only PyTorch
```

**All options:**
```bash
./install.sh --help
```

Or install manually:
```bash
# Create conda environment
conda create -n bbscore python=3.10 -y
conda activate bbscore

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio

# Install decord from conda-forge
conda install -c conda-forge decord -y

# Install dependencies
pip install -r requirements.txt
```

### 3. Activate the Environment

If you used the install script:
```bash
# Use the generated activation script
source activate_bbscore.sh

# Or activate conda directly
conda activate bbscore
```

The install script automatically configures the `SCIKIT_LEARN_DATA` environment variable.

**Manual setup** (if not using install script):
```bash
# Required: Set data directory (50GB+ free space recommended)
export SCIKIT_LEARN_DATA="/path/to/your/data/bbscore_data"

# Add to your shell config for persistence
echo 'export SCIKIT_LEARN_DATA="/path/to/your/data/bbscore_data"' >> ~/.bashrc
source ~/.bashrc
```

### 4. Run Your First Benchmark

```bash
python run.py --model alexnet_trained --layer features.12 --benchmark FMD --metric dual_ridge_cv_classifier
```

This scores AlexNet on material classification (FMD) in about a minute on a CPU and should print an accuracy close to 0.62. The result is saved to `$SCIKIT_LEARN_DATA/results/alexnet_trained_features.12_FMD.pkl`. For a neural benchmark, see [Recommended Workflow](#recommended-workflow).

---

## For Students: Step-by-Step Guide

### What You Need

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| RAM | 8 GB | 16+ GB |
| GPU | None (CPU works) | 4+ GB VRAM |
| Disk | 50 GB | 100+ GB |
| Python | 3.9+ | 3.11 |

**No GPU?** Everything runs on a CPU, only slower:
- Use the offline benchmarks with `ridge` (for example `NSDV1Shared`). The `Online*` benchmarks need `online_linear_regressor`, which trains for many epochs and is slow without a GPU.
- Start with small models (`resnet18`, `alexnet_trained`).
- The small behavioral benchmarks `FMD`, `Cheng2023Numerosity` and `THINGSOddOneOut` take about a minute each on a CPU, `CIFAR10H` about five minutes.

### Validate Your Setup

Before starting your project, run the validation script to confirm your machine can handle the full pipeline. Note that this may take a while (~20 minutes) given we have to download the neural datasets.

```bash
python validate.py
```

This runs three tiers of checks:

| Tier | What it tests | Time |
|------|---------------|------|
| **1. Environment** | Python version, dependencies, registries, hardware (RAM, GPU, disk) | ~30s |
| **2. Model Inference** | Loads ResNet-18 (vision) and GPT-2 Small (language), runs forward passes | ~2-3 min |
| **3. Data & Pipeline** | Downloads NSD and LeBel2023 datasets, validates data shapes, runs ridge and temporal RSA on synthetic data | ~5-30 min (first run downloads data) |

**All three tiers must pass before you start your project.**

You can run individual tiers to isolate issues:
```bash
python validate.py --tier 1     # Environment only
python validate.py --tier 2     # Environment + model inference
python validate.py --tier 3     # All tiers (default)
```

Expected output on a working setup:
```
  Validation Summary
  PASS  Tier 1: Environment & Dependencies  (1s)
  PASS  Tier 2: Model Loading & Inference   (45s)
  PASS  Tier 3: Data & Pipeline             (120s)

  Your machine is ready for BBScore experiments.
```

### Metric-Benchmark Compatibility

Not all metrics work with all benchmarks. The framework validates this automatically, but here is the reference:

| Benchmark Type | Compatible Metrics |
|---|---|
| **NSD, TVSD, BMD, LeBel2023** (offline neural) | `ridge`, `torch_ridge`, `pls`, `rsa`, `temporal_rsa`, `versa`, `bidirectional`, `one_to_one`, `soft_matching`, `semi_matching`, `temporal_ridge`, `inverse_ridge` |
| **LeBel2023TR** (TR-level language) | `ridge`, `temporal_rsa` |
| **LeBel2023Audio** (audio average) | `ridge`, `torch_ridge`, `pls`, `rsa`, `temporal_rsa`, `versa`, `bidirectional`, `one_to_one`, `soft_matching`, `semi_matching`, `temporal_ridge`, `inverse_ridge` |
| **LeBel2023AudioTR** (TR-level audio) | `ridge`, `temporal_rsa` |
| **OnlineTVSD** | `online_linear_regressor` |
| **OnlinePhysionContact** | `physion_contact_prediction`, `physion_contact_detection` |
| **OnlinePhysionPlacement** | `physion_placement_prediction`, `physion_placement_detection` |
| **(Augmented)SSV2** | `online_linear_classifier`, `online_transformer_classifier` |
| **Behavioral benchmarks** | one metric each; see [Behavioral Benchmarks](#behavioral-benchmarks) |
| **Physion{Contact,Placement}{Detection,Prediction}** (offline Physion) | `offline_regression`, `offline_similarity`, and the matching `physion_*_dual_ridge` |

Using an incompatible metric will print a warning with the list of compatible options.

**Note on TR-level benchmarks:** `LeBel2023TR` and `LeBel2023AudioTR` are standalone classes that bypass the standard `BenchmarkScore` pipeline. They implement their own `GroupKFold` ridge regression internally (using `sklearn.linear_model.RidgeCV` with story-level cross-validation), which is distinct from the `temporal_ridge` metric in the registry. The registry's `temporal_ridge` (`Ridge3DChunkedMetric`) expects 3D chunked features from the standard pipeline and is not compatible with TR-level benchmarks. Use `ridge` for encoding accuracy and `temporal_rsa` for representational geometry comparisons.

### Recommended Workflow

1. **Start with small experiments:**
   ```bash
   # About 20 minutes on a CPU
   python run.py --model resnet18 --layer _orig_mod.resnet.encoder.stages.3 --benchmark NSDV1Shared --metric ridge
   ```

2. **Scale up gradually:**
   ```bash
   python run.py --model dinov2_base --layer encoder.layer.11 --benchmark NSDV1Shared --metric ridge
   ```

   Layer names differ between models; see [Finding Layer Names](#finding-layer-names).

---

## Available Components

### Benchmark Examples

| Benchmark | Type | Memory | Description |
|-----------|------|--------|-------------|
| `BMD_V1` | Video | Low | Human fMRI V1, 3-second video clips (BOLD Moments Dataset) |
| `NSDV1Shared` | Image | Low | Human fMRI V1 (NSD dataset) |
| `TVSDV4` | Image | High | Macaque V4 spiking responses to THINGS photos |
| `SSV2` | Video | High | Something-Something-V2 |
| `LeBel2023{UTS01-08}` | Text/fMRI | Low | Language comprehension fMRI |
| `LeBel2023TR{UTS01-08}` | Text/fMRI | Low | TR-level language encoding |
| `LeBel2023Audio{UTS01-08}` | Audio/fMRI | Low | Audio comprehension fMRI |
| `LeBel2023AudioTR{UTS01-08}` | Audio/fMRI | Low | TR-level audio encoding |

### Models (Examples)

| Model | Parameters | VRAM | Type |
|-------|------------|------|------|
| `resnet18` | 11M | 2 GB | Image |
| `resnet50` | 26M | 3 GB | Image |
| `alexnet_trained` | 61M | 2 GB | Image |
| `dinov2_base` | 86M | 4 GB | Image |
| `dinov2_large` | 304M | 8 GB | Image |
| `videomae_base` | 87M | 8 GB | Video |
| `clip_vit_b_32` | 151M | 4 GB | Image |
| `whisper_base` | 74M | 2 GB | Audio |
| `wav2vec2_base` | 95M | 2 GB | Audio |
| `hubert_base` | 95M | 2 GB | Audio |

These are examples. `python check_system.py --list` prints every model (over 700, including the lab's own model sets).

### Metrics

| Metric | GPU Required | Description |
|--------|--------------|-------------|
| `ridge` | No | Ridge regression (sklearn) |
| `online_linear_regressor` | Recommended but not required | Online ridge with SGD and L2 regularization |
| `pls` | No | Partial Least Squares |
| `rsa` | No | Representational Similarity Analysis |
| `dual_ridge_*`, `numerosity_comparison`, `odd_one_out`, `imagenet_readout_transfer` | No | Readouts of the behavioral benchmarks; see [Behavioral Benchmarks](#behavioral-benchmarks) |

---

## Behavioral Benchmarks

These benchmarks ask whether a model layer carries the information people use on a task. Every one works the same way: BBScore extracts the layer's features for every photo or video, fits a ridge readout on the training items, picks the ridge penalty on held-out training items, and scores the readout on test items it never saw. `THINGSOddOneOut` is the one exception; it fits nothing and compares the layer's similarities with people's odd-one-out choices. Scores are raw accuracies or correlations, not divided by a noise ceiling.

Each benchmark has one metric, listed in the table. If you leave out `--metric`, run.py uses it. The data downloads on first use and is checked against its md5.

| Benchmark | What the readout is asked | `--metric` | Download | Source |
|---|---|---|---|---|
| `FMD` | Name the material (10 materials) | `dual_ridge_cv_classifier` | 50 MB | Sharan, Rosenholtz & Adelson 2014 |
| `CIFAR10H` | Name the object (10 classes) | `dual_ridge_classifier` | 30 MB | Peterson et al. 2019 |
| `FGVCAircraft` | Name the aircraft variant (100 variants) | `dual_ridge_classifier` | 1.5 GB | Maji et al. 2013 |
| `VTABNatural`, `VTABSpecialized`, `VTABStructured` | 19 classification tasks, each scored alone | `dual_ridge_classifier` | 0.5, 0.2, 0.3 GB | Zhai et al. 2019 |
| `SVRT` | 23 same-different and spatial-relation problems, each scored alone | `dual_ridge_classifier` | 150 MB | Fleuret et al. 2011 |
| `Cheng2023Numerosity` | Which of two dot pictures has more dots | `numerosity_comparison` | 110 MB | Cheng et al. 2023 |
| `THINGSOddOneOut` | Which of three objects is the odd one out (agreement with people) | `odd_one_out` | 330 MB | Hebart et al. 2019, 2023 |
| `Pathfinder14` | Are two dots joined by one curved path? | `dual_ridge_large_readout` | 570 MB | Linsley et al. 2018 |
| `IRAVEN` | Which answer completes a 3 x 3 puzzle? | `dual_ridge_large_readout` | 3.2 GB | Hu et al. 2021 |
| `LaMem` | How memorable is the photo? | `dual_ridge_large_readout` | 2.8 GB | Khosla et al. 2015 |
| `ObjectNet` | Objects at odd angles and places, scored with an ImageNet readout | `imagenet_readout_transfer` | 3.6 GB + 12.5 GB ImageNet | Barbu et al. 2019 |
| `ModelVsHuman` | Distorted and cue-conflict photos: accuracy, error consistency with people, shape bias | `imagenet_readout_transfer` | 0.9 GB + 12.5 GB ImageNet | Geirhos et al. 2021 |
| `IntPhys2` | Is the physics in the video possible? | `dual_ridge_pair_accuracy` | 1.2 GB | Bordes et al. 2025 |
| `GRASP` | Is the physics in the video possible? (16 conditions) | `dual_ridge_pair_accuracy` | 5.4 GB | Jassim et al. 2024 |
| `McMahon2023SocialActions` | People's ratings of 12 social features of two-person videos | `dual_ridge_rating_correlation` | 320 MB | McMahon, Bonner & Isik 2023 |
| `HMDB51` | Name the action (51 actions) | `dual_ridge_classifier` | 2.2 GB | Kuehne et al. 2011 |
| `UCF101` | Name the action (101 actions) | `dual_ridge_classifier` | 7.2 GB | Soomro, Zamir & Shah 2012 |
| `Diving48` | Name the dive (classes differ only in the order of movements) | `dual_ridge_classifier` | 9.7 GB | Li, Li & Vasconcelos 2018 |
| `SSV2Classification` | Name the hand-object action (40 classes) | `dual_ridge_classifier` | 3.9 GB (shared with `SSV2Pruned`) | Goyal et al. 2017 |

The two ImageNet readouts share one 12.5 GB download. The offline Physion benchmarks (`PhysionContactDetection`, `PhysionContactPrediction`, `PhysionPlacementDetection`, `PhysionPlacementPrediction`) also take a ridge readout: pass the metric with the same name in lower case plus `_dual_ridge`, for example `physion_contact_detection_dual_ridge` (Bear et al. 2021).

Scores print at the end of the run and are saved to `$SCIKIT_LEARN_DATA/results/<model>_<layer>_<benchmark>.pkl` (set `RESULTS_PATH` to save them elsewhere).

```python
import os, pickle

path = os.path.join(os.environ['SCIKIT_LEARN_DATA'], 'results', 'alexnet_trained_features.12_FMD.pkl')
with open(path, 'rb') as f:
    result = pickle.load(f)
print(result['metrics'][0]['dual_ridge_cv_classifier']['accuracy'])  # 0.619
```

---

## Command Reference

### Basic Run
```bash
python run.py --model <MODEL> --layer <LAYER> --benchmark <BENCHMARK> --metric <METRIC>
```

### Common Options
```bash
--batch-size 8       # Adjust based on your GPU memory
--metric-params '{"n_epochs": 2}'   # change metric settings (JSON), for example fewer epochs for online_linear_regressor
```

run.py uses the first visible GPU, or the CPU if there is none. Choose with `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=1 python run.py ...   # use GPU 1
CUDA_VISIBLE_DEVICES= python run.py ...    # use the CPU
```

### Examples

```bash
# Image model on NSD (human fMRI); about 30 minutes on a CPU
python run.py --model resnet50 --layer _orig_mod.resnet.encoder.stages.3 --benchmark NSDV1Shared --metric ridge

# ResNet-50 on macaque V1 (online metric), cut to 2 epochs and one learning rate; about 8 minutes on a GPU
python run.py --model resnet50 --layer _orig_mod.resnet.encoder.stages.3 --benchmark OnlineTVSDV1 --metric online_linear_regressor --metric-params '{"n_epochs": 2, "lr_options": [0.001], "wd_options": [0.0]}'

# Audio TR-level benchmark (human fMRI)
python run.py --model wav2vec2_base --layer _orig_mod.encoder.layers.11 --benchmark LeBel2023AudioTRUTS01 --metric ridge

# Fast alpha search for high-dimensional features; about 1 hour 45 minutes on a CPU
python run.py --model dinov2_large --layer encoder.layer.23 --benchmark NSDV1Shared --metric ridge --subsample-features-for-alpha 2000

# Behavioral, video: possible versus impossible physics (IntPhys 2); about 4 minutes on a CPU
python run.py --model alexnet_trained --layer features.12 --benchmark IntPhys2 --metric dual_ridge_pair_accuracy
```

### Finding Layer Names

To see available layer names for any model, print the model architecture:
```python
from models import MODEL_REGISTRY

# Get the model class
model_info = MODEL_REGISTRY['resnet18']
model_instance = model_info['class']()
model = model_instance.get_model('ResNet18')

# Print all layer names
for name, module in model.named_modules():
    print(name)
```

### List Available Options
```bash
python check_system.py --list
```

---

## Troubleshooting

### Out of Memory (GPU)
```bash
# Reduce batch size
python run.py ... --batch-size 2

# Use CPU
CUDA_VISIBLE_DEVICES= python run.py ... --metric ridge
```

### No GPU / Installation Issues
```bash
# Reinstall with CPU-only PyTorch (smaller download, always works)
./install.sh --quick --cpu-only
```

### Out of Memory (RAM)
- Use `Online*` benchmarks instead of standard ones
- Use smaller models
- Big behavioral sets keep every feature in memory. SVRT has 92,000 photos, and ObjectNet and ModelVsHuman fit their readout on 50,000 ImageNet photos, so they can need tens of GB of RAM.
- `export BBS_FEATURE_USE_MEMMAP=1` keeps features on disk under `$SCIKIT_LEARN_DATA` instead of in RAM.

### Slow Training
- Install cuML for 50x faster ridge regression: https://docs.rapids.ai/api/cuml/stable/
- Use `--subsample-features-for-alpha 2000` for faster alpha search

### Dataset Download Issues
- Ensure `SCIKIT_LEARN_DATA` is set to a writable directory
- Check you have enough disk space
- Some datasets require AWS credentials (see `data/` folder)
- A behavioral set needs about twice its download size free while it unpacks.

### A numba CUDA traceback without a GPU
On a machine without a GPU, a run can print a numba CUDA traceback near the start. It is harmless; the run goes on on the CPU.

---

## Loss Functions for OnlineLinearRegressor

When using `OnlineLinearRegressor`, you can choose different loss functions:

| Loss Type | Description |
|-----------|-------------|
| `mse` | **Default** - Mean squared error with L2 regularization |
| `correlation` | Pearson correlation loss |
| `combined` | MSE + correlation (tune `correlation_weight`) |
| `ccc` | Concordance Correlation Coefficient (combines correlation + scale) |
| `ccc_mse` | CCC + MSE combined |

**Example:**
```python
from metrics import OnlineLinearRegressor

# Default configuration (MSE + L2)
metric = OnlineLinearRegressor(
    input_feature_dim=768,
    loss_type='mse',  # Default
    n_epochs=100,
)

# Alternative: CCC loss is also available
metric_ccc = OnlineLinearRegressor(
    input_feature_dim=768,
    loss_type='ccc',
    n_epochs=100,
)
```

---

## Project Structure

```
bbscore_public/
├── benchmarks/          # Benchmark definitions (NSD, TVSD, Physion, behavioral tasks, etc.)
│   └── behavioral.py    # Shared code of the behavioral benchmarks
├── data/                # Dataset loaders and downloaders
│   └── behavioral.py    # Downloads the behavioral sets and checks their md5
├── metrics/             # Scoring methods (ridge, RSA, PLS, online, behavioral readouts)
│   └── losses.py        # Loss functions (MSE, CCC, Pearson, etc.)
├── models/              # Model wrappers (HuggingFace, TorchVision)
├── run.py               # Main entry point
├── eval.py              # Batch evaluation script
├── check_system.py      # System diagnostic tool
├── install.sh           # Interactive installation script
├── activate_bbscore.sh  # Environment activation (generated by install.sh)
└── requirements.txt     # Python dependencies
```

---

## Getting Help

1. **Check your system:** `python check_system.py`
2. **List options:** `python check_system.py --list`

