"""
Alljoined1 — EEG with NSD Stimuli (Xu et al. 2024)
===================================================

Dataset: 64-channel BioSemi EEG, 8 humans, ~960 NSD images, 4 repetitions.
Source:  HuggingFace dataset "Alljoined/05_125" (0.5-125 Hz frequency band)
Paper:   Xu et al. (2024). "Alljoined1 — A dataset for EEG-to-Image decoding."

Experimental Design:
    - 8 subjects (6 male, 2 female; mean age 22 +/- 0.64)
    - 2 sessions per subject:
        * Odd sessions (session=1):  subject-unique images (~9,000)
        * Even sessions (session=2): shared images (~960 NSD stimuli)
    - ~960 NSD images from the "shared1000" subset, shown to all 8 subjects
    - 4 repetitions per image (2 per block x 2 blocks)
    - 63 EEG channels (64 minus reference; standard 10-20 montage)
    - 512 Hz sampling rate, epochs: -50ms to +600ms

Data Flow (Option B — direct from HuggingFace):
    1. Download Alljoined/05_125 from HuggingFace (~5.66 GB, one-time)
    2. Filter to shared images (even sessions, session == 2)
    3. Find images present for all 8 subjects
    4. For each (subject, image) pair: average EEG across time → (63,)
    5. Average across 4 repetitions → (63,) mean response per subject per image
    6. Concatenate 8 subjects → 504 features (8 x 63 channels)
    7. Cache as local NPZ for subsequent runs (loads instantly)

HuggingFace Dataset Schema:
    EEG:        Sequence(Sequence(float64))  # (63 channels, ~334 timepoints)
    subject_id: int32                         # 1-8
    session:    int32                         # 1 (unique) or 2 (shared)
    block:      int32                         # block within session
    trial:      int32                         # trial within session
    73k_id:     int32                         # NSD 73k stimulus ID (1-indexed)
    coco_id:    int32                         # MS-COCO image ID
    curr_time:  float32                       # event onset time (seconds)

Stimulus Images:
    NSD shared1000 images, loaded from NSD subject PKL (Google Drive).
    Mapping from HuggingFace 73k_id → shared1000 index via nsd_expdesign.mat
    downloaded from the NSD public S3 bucket.
"""

import numpy as np
import os
import scipy.io as sio

from PIL import Image
from sklearn.datasets import get_data_home
from typing import Optional, Callable

from data.base import BaseDataset
from data.utils import harmonic_mean_reps, reliability_of_mean


# ── Constants ────────────────────────────────────────────────────────
SPLIT_SEED = 42
TEST_FRACTION = 0.2

# HuggingFace dataset identifier.
# Alljoined1 provides multiple frequency band variants:
#   05_125:  0.5-125 Hz (full bandwidth, recommended for BBScore)
#   14_70:   14-70 Hz
#   55_95:   55-95 Hz (gamma band)
#   5_95:    5-95 Hz
HF_DATASET = "Alljoined/05_125"

# Google Drive file ID for NSD subj01 PKL (contains shared1000 images).
# Same file as used by the NSD benchmark — reused here for stimulus images.
NSD_SUBJ01_GDRIVE_ID = '13cRiwhjurCdr4G2omRZSOMO_tmatjdQr'

# NSD experiment design file on public S3 (small, ~100 KB).
# Contains sharedix: (1000,) array of 1-indexed NSD 73k IDs for shared1000 images.
# Used to map HuggingFace 73k_ids → shared1000 image index → PKL array position.
NSD_EXPDESIGN_URL = (
    "https://natural-scenes-dataset.s3.amazonaws.com/"
    "nsddata/experiments/nsd/nsd_expdesign.mat"
)

# 8 subjects x 63 EEG channels = 504 total features
N_SUBJECTS = 8
N_CHANNELS = 63


def _get_alljoined_split_indices(n_images, train):
    """Fixed 80/20 train/test split with deterministic shuffle."""
    rng = np.random.RandomState(SPLIT_SEED)
    indices = np.arange(n_images)
    rng.shuffle(indices)
    split = int(n_images * (1 - TEST_FRACTION))
    return sorted(indices[:split]) if train else sorted(indices[split:])


def _get_shared_data_dir():
    """Return the shared data directory for processed Alljoined1 data.

    Both the StimulusSet and Assembly use this directory so they share
    the same processed NPZ files and image_ids ordering.
    """
    return os.path.join(get_data_home(), 'Alljoined1')


def _ensure_processed_data(root_dir, overwrite=False, compute_temporal=True):
    """
    Download and process Alljoined1 EEG data from HuggingFace.

    This is a ONE-TIME operation:
        - Download: ~5.66 GB from HuggingFace (Parquet format)
        - Processing: ~5-15 min depending on hardware
        - Output: two small NPZ files cached for all subsequent runs

    Processing pipeline:
        1. Load all trials from HuggingFace (both train/test splits)
        2. Filter to shared images (even sessions only)
        3. Find images present for all 8 subjects
        4. For non-temporal: average EEG across ~334 timepoints → (63,) per trial
        5. Group by (subject, image), average across 4 repetitions
        6. Concatenate 8 subjects → 504 channels
        7. Build repetition array for split-half ceiling computation

    Produces:
        alljoined1_eeg_v2.npz:
            image_ids:  (N,) NSD 73k_ids in sorted order
            eeg_mean:   (N, 504) mean EEG response per image
            eeg_reps:   (min_reps, N, 504) individual reps for ceiling
            n_reps:     (N, 8) repeats averaged per image and subject

        alljoined1_temporal_v2.npz (if compute_temporal=True):
            image_ids:  (N,) same ordering as above
            eeg_temporal: (N, 504, T) keeping time dimension
            eeg_reps:   (min_reps, N, 504) same as above (time-averaged)
            n_reps:     (N, 8) same as above

    The "_v2" files add n_reps; files without it are not read.
    """
    os.makedirs(root_dir, exist_ok=True)
    npz_path = os.path.join(root_dir, 'alljoined1_eeg_v2.npz')
    temporal_path = os.path.join(root_dir, 'alljoined1_temporal_v2.npz')

    # Check if already processed
    need_base = not os.path.exists(npz_path) or overwrite
    need_temporal = compute_temporal and (
        not os.path.exists(temporal_path) or overwrite)

    if not need_base and not need_temporal:
        return

    # ── Step 1: Import and download from HuggingFace ──
    try:
        from datasets import load_dataset, concatenate_datasets
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required for Alljoined1. "
            "Install it with: pip install datasets"
        )

    print("=" * 60)
    print("Alljoined1: Downloading EEG data from HuggingFace")
    print(f"Dataset: {HF_DATASET} (~5.66 GB download)")
    print("This is a one-time operation. Results will be cached locally.")
    print("=" * 60)

    ds = load_dataset(HF_DATASET)

    # Combine HuggingFace's train/test splits — we apply our own 80/20 split.
    # HuggingFace split: 34,354 train + 8,716 test = 43,070 total trials
    all_data = concatenate_datasets([ds['train'], ds['test']])
    print(f"Total trials loaded: {len(all_data)}")

    # ── Step 2: Filter to shared images (even sessions) ──
    # Even sessions (session == 2) contain the ~960 images shown to all subjects.
    # Odd sessions (session == 1) contain subject-unique images.
    shared_data = all_data.filter(
        lambda x: x['session'] == 2,
        desc="Filtering shared images (even sessions)",
    )
    print(f"Shared trials: {len(shared_data)}")

    # ── Step 3: Convert to pandas for efficient grouping ──
    import pandas as pd
    print("Converting to pandas DataFrame...")
    df = shared_data.to_pandas()

    # ── Step 4: Find images shared by ALL 8 subjects ──
    # Some images might have been missed by a subject (e.g., artifact rejection).
    # We only keep images that appear for all 8 subjects.
    img_subj_counts = df.groupby('73k_id')['subject_id'].nunique()
    shared_ids = sorted(
        img_subj_counts[img_subj_counts == N_SUBJECTS].index.tolist())
    df = df[df['73k_id'].isin(shared_ids)]
    n_images = len(shared_ids)
    print(f"Images shared across all {N_SUBJECTS} subjects: {n_images}")

    # ── Step 5: Compute time-averaged EEG per trial ──
    # Each trial's EEG is (63 channels, T timepoints) stored as nested lists.
    # For non-temporal mode: average across T → (63,) per trial.
    print("Computing time-averaged EEG per trial...")
    eeg_time_avg = []
    for eeg in df['EEG'].values:
        arr = np.array(eeg)  # (63, T)
        eeg_time_avg.append(arr.mean(axis=1))  # (63,)
    df = df.copy()
    df['eeg_flat'] = eeg_time_avg

    # ── Step 6: Group by (subject, image) and average across repetitions ──
    subjects = sorted(df['subject_id'].unique())
    assert len(subjects) == N_SUBJECTS, (
        f"Expected {N_SUBJECTS} subjects, got {len(subjects)}")

    # Per-subject arrays: (n_images, 63)
    all_mean_parts = []
    # Per-subject repetitions: list of (n_reps, 63) per image
    all_reps_parts = []
    min_reps = float('inf')

    # Temporal data (only computed if needed)
    all_temporal_parts = [] if need_temporal else None

    print(f"Processing {N_SUBJECTS} subjects...")
    for subj in subjects:
        subj_df = df[df['subject_id'] == subj]
        subj_mean = []
        subj_reps = []
        subj_temporal = []

        for img_id in shared_ids:
            trials = subj_df[subj_df['73k_id'] == img_id]

            # Time-averaged: stack all reps → (n_reps, 63) → mean → (63,)
            reps = np.array(trials['eeg_flat'].tolist())
            subj_mean.append(reps.mean(axis=0))
            subj_reps.append(reps)
            min_reps = min(min_reps, len(reps))

            # Temporal: stack all reps → (n_reps, 63, T) → mean → (63, T)
            if need_temporal:
                trial_eegs = [np.array(e) for e in trials['EEG'].values]
                mean_temporal = np.mean(trial_eegs, axis=0)  # (63, T)
                subj_temporal.append(mean_temporal)

        all_mean_parts.append(np.stack(subj_mean))  # (n_images, 63)
        all_reps_parts.append(subj_reps)
        if need_temporal:
            all_temporal_parts.append(
                np.stack(subj_temporal))  # (n_images, 63, T)
        print(f"  Subject {subj}: {len(subj_df)} trials")

    min_reps = int(min_reps)
    print(f"Minimum reps per image per subject: {min_reps}")

    # ── Step 7: Concatenate subjects along channel axis ──
    # eeg_mean: (n_images, 504) where 504 = 8 subjects x 63 channels
    eeg_mean = np.concatenate(all_mean_parts, axis=1)
    print(f"eeg_mean shape: {eeg_mean.shape}")

    # ── Step 8: Build repetition array for ceiling computation ──
    # Subsample to min_reps for balanced split-half analysis.
    # Uses deterministic RNG (seed=42) for reproducibility.
    rng = np.random.RandomState(SPLIT_SEED)
    rep_parts = []
    for subj_reps in all_reps_parts:
        part = []
        for img_reps in subj_reps:
            chosen = rng.choice(len(img_reps), min_reps, replace=False)
            part.append(img_reps[chosen])
        # Stack: (min_reps, n_images, 63)
        part = np.stack(part, axis=1)
        rep_parts.append(part)

    eeg_reps = np.concatenate(rep_parts, axis=2)  # (min_reps, n_images, 504)
    print(f"eeg_reps shape: {eeg_reps.shape}")
    # Repeats behind each mean: (n_images, 8 subjects)
    n_reps = np.array([[len(r) for r in subj_reps]
                       for subj_reps in all_reps_parts]).T

    # ── Step 9: Save non-temporal NPZ ──
    image_ids = np.array(shared_ids)
    np.savez_compressed(
        npz_path,
        image_ids=image_ids,
        eeg_mean=eeg_mean,
        eeg_reps=eeg_reps,
        n_reps=n_reps,
    )
    print(f"Saved non-temporal data to {npz_path}")

    # ── Step 10: Save temporal NPZ (if requested) ──
    if need_temporal and all_temporal_parts:
        # eeg_temporal: (n_images, 504, T) where T ~ 334 timepoints
        eeg_temporal = np.concatenate(all_temporal_parts, axis=1)
        np.savez_compressed(
            temporal_path,
            image_ids=image_ids,
            eeg_temporal=eeg_temporal,
            eeg_reps=eeg_reps,  # time-averaged; unused in temporal mode
            n_reps=n_reps,
        )
        print(f"Saved temporal data to {temporal_path}")
        print(f"  eeg_temporal shape: {eeg_temporal.shape}")

    print("Alljoined1 processing complete.")


class Alljoined1StimulusSet(BaseDataset):
    """
    NSD shared images for Alljoined1 EEG benchmark.

    Downloads NSD images from the subject PKL on Google Drive, using the
    NSD experiment design file (nsd_expdesign.mat) to map 73k_ids to
    shared1000 image indices.

    Images are cached as individual PNGs named by their NSD 73k_id.
    On first run: triggers EEG processing (to get image_ids), downloads
    NSD PKL, extracts images. Subsequent runs load from cache.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
        train: bool = True,
    ):
        super().__init__(root_dir)
        self.overwrite = overwrite
        self.preprocess = preprocess
        self.train = train
        self.image_paths = None

    def _prepare_images(self):
        """
        Download NSD images and set up train/test split.

        Dependency: requires processed EEG data (for image_ids ordering).
        If not cached, this triggers the full HuggingFace download pipeline.

        Image mapping:
            1. Get list of NSD 73k_ids from processed EEG data
            2. Download nsd_expdesign.mat → extract sharedix mapping
               sharedix[i] = NSD 73k_id of the (i+1)th shared1000 image
            3. Download NSD subj01 PKL → image_data['test'] has 1000 images
               in shared1000 order
            4. Map: 73k_id → sharedix position → PKL image array
            5. Save as nsd{73k_id:05d}.png
        """
        images_dir = os.path.join(self.root_dir, 'images')
        data_dir = _get_shared_data_dir()

        # Ensure processed EEG data exists (needed for image_ids ordering).
        # If not cached, this downloads from HuggingFace (~5.66 GB, one-time).
        _ensure_processed_data(
            data_dir, overwrite=self.overwrite, compute_temporal=False)

        # Load image_ids from processed NPZ
        npz_path = os.path.join(data_dir, 'alljoined1_eeg_v2.npz')
        image_ids = np.load(npz_path)['image_ids']

        if not os.path.isdir(images_dir) or self.overwrite:
            os.makedirs(images_dir, exist_ok=True)

            # ── Download NSD experiment design for shared1000 mapping ──
            # sharedix: (1000,) array of 1-indexed NSD 73k stimulus IDs
            # for the shared1000 images. sharedix[0] = 73k_id of shared #1.
            expdesign_fname = 'nsd_expdesign.mat'
            expdesign_path = os.path.join(self.root_dir, expdesign_fname)
            if not os.path.exists(expdesign_path) or self.overwrite:
                print("Downloading NSD experiment design (~100 KB)...")
                self.fetch(
                    source=NSD_EXPDESIGN_URL,
                    filename=expdesign_fname,
                    force_download=self.overwrite,
                )

            expdesign = sio.loadmat(expdesign_path)
            sharedix = expdesign['sharedix'].flatten()  # (1000,) 1-indexed

            # Build reverse mapping: 73k_id → index in shared1000 (0-based).
            # PKL image_data['test'][idx] = image for shared1000 image (idx+1).
            nsd73k_to_shared_idx = {
                int(sid): i for i, sid in enumerate(sharedix)}

            # ── Download NSD subj01 PKL for actual image arrays ──
            pkl_fname = 'subj01_nativesurface_nsdgeneral.pkl'

            # Check if NSD benchmark already has the PKL to avoid re-download
            nsd_pkl_path = os.path.join(
                get_data_home(), 'NSDAssembly', pkl_fname)
            if os.path.exists(nsd_pkl_path):
                print(f"Reusing existing NSD PKL from {nsd_pkl_path}")
                pkl_path = nsd_pkl_path
            else:
                pkl_path = os.path.join(self.root_dir, pkl_fname)
                if not os.path.exists(pkl_path) or self.overwrite:
                    url = (f'https://drive.google.com/uc?id='
                           f'{NSD_SUBJ01_GDRIVE_ID}&export=download')
                    print("Downloading NSD subj01 PKL for stimulus images...")
                    self.fetch(
                        source=url,
                        filename=pkl_fname,
                        method='gdown',
                        force_download=self.overwrite,
                    )

            Y = np.load(pkl_path, allow_pickle=True)
            all_test_images = Y['image_data']['test']  # 1000 shared images

            # ── Extract and save images for each 73k_id ──
            print(f"Extracting {len(image_ids)} images to {images_dir}")
            n_mapped = 0
            for nsd_id in image_ids:
                nsd_id_int = int(nsd_id)
                if nsd_id_int not in nsd73k_to_shared_idx:
                    raise ValueError(
                        f"NSD 73k_id {nsd_id_int} not found in shared1000 "
                        f"(sharedix). The Alljoined1 dataset may use images "
                        f"outside the NSD shared1000 set.")
                shared_idx = nsd73k_to_shared_idx[nsd_id_int]
                img_array = all_test_images[shared_idx]
                img = Image.fromarray(img_array)
                img.save(os.path.join(
                    images_dir, f'nsd{nsd_id_int:05d}.png'))
                n_mapped += 1
            print(f"  Successfully mapped {n_mapped}/{len(image_ids)} images")

        # Build ordered image paths (same order as assembly's image_ids)
        all_paths = []
        for nsd_id in image_ids:
            path = os.path.join(images_dir, f'nsd{int(nsd_id):05d}.png')
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Image not found for NSD 73k_id {nsd_id} in "
                    f"{images_dir}")
            all_paths.append(path)

        # Apply deterministic train/test split
        indices = _get_alljoined_split_indices(len(all_paths), self.train)
        self.image_paths = [all_paths[i] for i in indices]

    def __len__(self):
        if self.image_paths is None:
            self._prepare_images()
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.image_paths is None:
            self._prepare_images()
        image = Image.open(self.image_paths[idx]).convert('RGB')
        return self.preprocess(image)


class Alljoined1StimulusTrainSet(Alljoined1StimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), Alljoined1StimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=True,
        )


class Alljoined1StimulusTestSet(Alljoined1StimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), Alljoined1StimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=False,
        )


class Alljoined1Assembly(BaseDataset):
    """
    EEG assembly for Alljoined1 (Xu et al. 2024).

    64-channel BioSemi EEG (63 after preprocessing), 8 subjects,
    ~960 NSD shared images, 4 repetitions per image.

    Data is downloaded from HuggingFace and processed on-the-fly on first use.
    Processed results are cached as NPZ files for subsequent runs.

    Non-temporal mode (default):
        EEG averaged across time → (N, 504) where 504 = 8 subjects x 63 channels.
        Used with standard ridge regression.

    Temporal mode:
        EEG keeping time dimension → (N, 504, T) where T ~ 334 timepoints.
        Used with temporal ridge regression.

    Noise ceiling: per-channel reliability of the test-image means
    (split-half on an equal number of repeats per image, carried by
    Spearman-Brown to the harmonic-mean repeat count of the test
    images). Temporal mode has no ceiling (None): the repeats are
    stored time-averaged only, and the time-averaged reliability is
    not that of a single time point.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        temporal: bool = False,
        overwrite: bool = False,
    ):
        super().__init__(root_dir)
        self.temporal = temporal
        self.overwrite = overwrite
        self.train_data = None
        self.test_data = None
        self.ceiling = None

    def _load_data(self):
        """
        Load processed EEG data, triggering HuggingFace download if needed.

        On first run: downloads ~5.66 GB from HuggingFace and processes
        into NPZ format (~5-15 min). Subsequent runs load from cache.
        """
        data_dir = _get_shared_data_dir()
        _ensure_processed_data(
            data_dir,
            overwrite=self.overwrite,
            compute_temporal=self.temporal,
        )

        if self.temporal:
            npz_path = os.path.join(data_dir, 'alljoined1_temporal_v2.npz')
        else:
            npz_path = os.path.join(data_dir, 'alljoined1_eeg_v2.npz')

        return np.load(npz_path)

    def prepare_data(self):
        """Load EEG data, compute ceiling, and apply train/test split."""
        data = self._load_data()

        if self.temporal:
            eeg = data['eeg_temporal']   # (N, 504, T)
        else:
            eeg = data['eeg_mean']       # (N, 504)

        image_ids = data['image_ids']
        n_images = len(image_ids)

        # Train/test split
        train_idx = _get_alljoined_split_indices(n_images, train=True)
        test_idx = _get_alljoined_split_indices(n_images, train=False)

        # Ceiling from repetitions, for the repeats behind the
        # test-image means. Channels are 8 subjects x 63,
        # subject-major. The repeats are time-averaged, so temporal
        # mode gets no ceiling: per-time-point scores are less
        # reliable than the time average and stay unceiled.
        if self.temporal:
            self.ceiling = None
        else:
            eeg_reps = data['eeg_reps']  # (min_reps, N, 504)
            n_eff = harmonic_mean_reps(data['n_reps'][test_idx], axis=0)
            n_eff = np.repeat(n_eff, eeg_reps.shape[2] // n_eff.shape[0])
            self.ceiling = reliability_of_mean(eeg_reps, n_eff,
                                               n_splits=50)
        self.train_data = eeg[train_idx]
        self.test_data = eeg[test_idx]

    def get_assembly(self, train: bool = True):
        if self.train_data is None:
            self.prepare_data()
        data = self.train_data if train else self.test_data
        return data, self.ceiling

    def __len__(self):
        data = self._load_data()
        return data['image_ids'].shape[0]

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")


class Alljoined1AssemblyAll(Alljoined1Assembly):
    """Averaged EEG assembly (8 subjects x 63 channels = 504)."""

    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), Alljoined1Assembly.__name__)
        super().__init__(root_dir=root, temporal=False, **kwargs)


class Alljoined1AssemblyTemporal(Alljoined1Assembly):
    """Temporal EEG assembly (504 channels x T timepoints)."""

    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), Alljoined1Assembly.__name__)
        super().__init__(root_dir=root, temporal=True, **kwargs)
