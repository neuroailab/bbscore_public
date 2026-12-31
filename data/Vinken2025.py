"""
Vinken et al. 2025 (PNAS) — Macaque Electrophysiology with NSD Stimuli
=======================================================================

Dataset: 5 macaques recorded with Utah/FMA arrays viewing NSD shared1000 images.
Source:  https://osf.io/vh2pd/ (OSF, public access, no authentication required)
Paper:   Vinken, Konkle, & Bhatt (2025). "Representations of naturalistic
         stimulus complexity in macaque V1, CIT, and AIT." PNAS.

Brain Regions:
    V1:  Anthony (34 channels)
    cIT: OtherGuy (64 ch) + Paul (64 ch) = 128 channels total
    aIT: Baby1 (64 ch) + Red (76 ch) = 140 channels total

Data Flow (Option B — direct from source):
    1. Spike data:  Downloaded from OSF as a single zip (~208 MB)
    2. Images:      Extracted from NSD subject PKL (Google Drive, same as NSD benchmark)

Processing Pipeline:
    1. Download zip from OSF → extract 5 monkey directories
    2. For each monkey:
       a. Parse Trates_v3.mat for response window (Snfo.rwin) and trial-image mapping
       b. Load spike rasters from rasters_v3.h5: (n_trials, n_ms, n_channels)
       c. Compute mean firing rate in response window → (n_trials, n_channels)
       d. Z-score normalize per channel (mean=0, std=1)
    3. Group trials by image, average across repetitions (~16-56 reps/image)
    4. Concatenate monkeys within each brain region along channel axis
    5. Noise ceiling per channel: split-half reliability on an equal
       number of repeats per image, carried by Spearman-Brown to the
       repeats the test-image means actually average
    6. Apply deterministic 80/20 train/test split on the 999 common images

Stimulus Images:
    The 999 NSD shared1000 images (image #195 excluded — not shown to Paul).
    Loaded from the NSD subject PKL (subj01) which contains image_data['test']:
    a list of 1000 numpy arrays (425x425x3 uint8) in shared1000 order.
"""

import h5py
import numpy as np
import os
import re
import scipy.io as sio
import zipfile

from PIL import Image
from sklearn.datasets import get_data_home
from typing import Optional, Callable

from data.base import BaseDataset
from data.utils import harmonic_mean_reps, reliability_of_mean


# ── Constants ────────────────────────────────────────────────────────
SPLIT_SEED = 42
TEST_FRACTION = 0.2

# OSF direct download URL for nsd_spike_data.zip (~208 MB).
# Single zip containing all 5 monkey directories with Trates_v3.mat and rasters_v3.h5.
# MD5: a466a051e8528ef4948f2aba01675679
# SHA256: d11685c1dd48f1ae886b1ca0b4479e6f0d837f41bc563013d7031d451c6c8a91
VINKEN_DATA_URL = "https://osf.io/download/237u5/"

# Google Drive file ID for NSD subj01 PKL.
# Contains image_data['test']: 1000 shared images as numpy arrays (425x425x3).
# Same file used by the NSD benchmark — we reuse it for stimulus images.
NSD_SUBJ01_GDRIVE_ID = '13cRiwhjurCdr4G2omRZSOMO_tmatjdQr'

# Paul didn't see image 195 (shared1000 indexing, 1-based).
# We use the 999 images that are common across all 5 monkeys.
ALL_SHARED_IDS = sorted(set(range(1, 1001)) - {195})

# Monkey metadata: brain area recorded and number of real (non-noise) channels.
# n_real = number of electrode channels with actual neural signal.
# Remaining channels in the recording array are noise/reference.
MONKEY_INFO = {
    'Anthony':   {'area': 'V1',  'n_real': 34},
    'Baby1':     {'area': 'aIT', 'n_real': 64},
    'OtherGuy':  {'area': 'cIT', 'n_real': 64},
    'Paul':      {'area': 'cIT', 'n_real': 64},
    'Red':       {'area': 'aIT', 'n_real': 76},
}

# Which monkeys contribute to each brain region benchmark.
REGION_MONKEYS = {
    'V1':  ['Anthony'],
    'cIT': ['OtherGuy', 'Paul'],
    'aIT': ['Baby1', 'Red'],
}


def _get_vinken_split_indices(n_images, train):
    """
    Fixed 80/20 train/test split with deterministic shuffle.

    Uses numpy RandomState(42) so split is identical across runs.
    Returns sorted indices to maintain a consistent image ordering.
    """
    rng = np.random.RandomState(SPLIT_SEED)
    indices = np.arange(n_images)
    rng.shuffle(indices)
    split = int(n_images * (1 - TEST_FRACTION))
    return sorted(indices[:split]) if train else sorted(indices[split:])


def _extract_trial_image_ids(mat_path):
    """
    Extract per-trial shared1000 image indices from Trates_v3.mat.

    The MATLAB workspace serializes image path strings in the format:
        '.\\shared1000\\shared{XXXX}_nsd{YYYYY}.png'
    where XXXX = shared1000 ID (1-indexed) and YYYYY = NSD stimulus ID.

    We regex-parse the raw workspace bytes to recover this mapping.
    This approach is necessary because the paths are embedded in MATLAB's
    internal workspace serialization format, not as a proper variable.

    Returns:
        trial_shared_ids: (n_trials,) int array, 1-indexed shared1000 IDs
        shared_to_nsd: dict mapping shared1000_id -> nsd_stimulus_id
    """
    data = sio.loadmat(mat_path)
    # __function_workspace__ contains serialized MATLAB workspace bytes
    fw = data['__function_workspace__'].flatten()
    wb = fw.tobytes()

    matches = re.findall(
        rb'\.\\shared1000\\shared(\d+)_nsd(\d+)\.png', wb)
    if not matches:
        raise ValueError(f"No image paths found in {mat_path}")

    trial_shared_ids = np.array([int(m[0]) for m in matches])
    shared_to_nsd = {int(m[0]): int(m[1]) for m in matches}

    return trial_shared_ids, shared_to_nsd


def _load_monkey_data(monkey_dir, monkey_name):
    """
    Load and process single-monkey electrophysiology data.

    Processing steps:
        1. Load response window (rwin) from Snfo structure in Trates_v3.mat.
           rwin specifies the millisecond range for computing firing rates.
        2. Load raw spike rasters from rasters_v3.h5:
           shape (n_trials, n_milliseconds, n_channels)
        3. Compute mean firing rate in response window: mean across ms axis
        4. Z-score normalize per channel across all trials (mean=0, std=1)
        5. Group trials by shared1000 image ID

    Returns:
        mean_by_image: dict {shared_id: (n_channels,) mean response}
        reps_by_image: dict {shared_id: (n_reps, n_channels) individual trial responses}
    """
    info = MONKEY_INFO[monkey_name]
    n_real = info['n_real']

    mat_path = os.path.join(monkey_dir, 'Trates_v3.mat')
    h5_path = os.path.join(monkey_dir, 'rasters_v3.h5')

    # Response window from Snfo structure.
    # MATLAB uses 1-indexed arrays, so subtract 1 for Python.
    mat_data = sio.loadmat(mat_path)
    snfo = mat_data['Snfo']
    rwin = snfo[0, 0]['rwin'].flatten().astype(int) - 1

    # Load spike rasters. Only first n_real channels contain neural signal;
    # remaining channels in the recording array are noise/reference.
    with h5py.File(h5_path, 'r') as f:
        rasters = f['rasters'][:, :, :n_real]  # (trials, ms, channels)

    # Mean firing rate in response window → one scalar per channel per trial
    rates = rasters[:, rwin, :].mean(axis=1).astype(np.float64)

    # Z-score per channel: subtract mean, divide by std.
    # This normalizes across channels with different baseline firing rates.
    mu = rates.mean(axis=0, keepdims=True)
    std = rates.std(axis=0, keepdims=True)
    std[std == 0] = 1.0  # Prevent division by zero for dead channels
    rates = (rates - mu) / std

    # Get per-trial image IDs by parsing MATLAB workspace
    trial_ids, _ = _extract_trial_image_ids(mat_path)
    assert len(trial_ids) == len(rates), \
        f"Trial count mismatch: {len(trial_ids)} IDs vs {len(rates)} trials"

    # Group trials by image: compute mean and keep individual repetitions.
    # Each image was shown ~16-56 times depending on the monkey.
    mean_by_image = {}
    reps_by_image = {}
    for img_id in sorted(set(trial_ids)):
        mask = trial_ids == img_id
        reps = rates[mask]
        mean_by_image[img_id] = reps.mean(axis=0)
        reps_by_image[img_id] = reps

    return mean_by_image, reps_by_image


class Vinken2025StimulusSet(BaseDataset):
    """
    NSD shared1000 images used in Vinken et al. 2025 macaque ephys.

    Downloads images from the NSD subject PKL on Google Drive (same source
    as the NSD benchmark). Extracts the 999 shared1000 images that were
    shown to all 5 monkeys (image #195 excluded — not shown to Paul).

    Images are cached as individual PNGs on disk for efficient lazy loading.
    On first run: downloads PKL (~2 GB) → extracts 999 images → saves as PNGs.
    On subsequent runs: loads directly from cached PNGs.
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
        Download NSD shared1000 images and set up train/test split.

        Image source: NSD subj01 PKL from Google Drive.
        The PKL's image_data['test'] contains 1000 shared images as numpy
        arrays in shared1000 order (index 0 = shared image #1, etc.).

        If the NSD benchmark has already downloaded this PKL, we reuse it
        to avoid a redundant ~2 GB download.
        """
        images_dir = os.path.join(self.root_dir, 'images')

        if not os.path.isdir(images_dir) or self.overwrite:
            os.makedirs(images_dir, exist_ok=True)

            # Check if NSD benchmark has already downloaded the PKL
            pkl_fname = 'subj01_nativesurface_nsdgeneral.pkl'
            nsd_pkl_path = os.path.join(
                get_data_home(), 'NSDAssembly', pkl_fname)

            if os.path.exists(nsd_pkl_path):
                print(f"Reusing existing NSD PKL from {nsd_pkl_path}")
                pkl_path = nsd_pkl_path
            else:
                # Download to our own directory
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

            # Load PKL and extract shared1000 test images.
            # image_data['test'] has 1000 numpy arrays in shared1000 order:
            # index 0 = shared image #1, index 1 = shared image #2, etc.
            Y = np.load(pkl_path, allow_pickle=True)
            all_test_images = Y['image_data']['test']

            # Save the 999 common images as individual PNGs.
            # ALL_SHARED_IDS = [1, 2, ..., 194, 196, ..., 1000] (1-indexed)
            # PKL images are 0-indexed: image_data['test'][0] = shared #1.
            print(f"Extracting {len(ALL_SHARED_IDS)} images to {images_dir}")
            for sid in ALL_SHARED_IDS:
                img_array = all_test_images[sid - 1]  # 1-indexed → 0-indexed
                img = Image.fromarray(img_array)
                img.save(os.path.join(images_dir, f'shared{sid:04d}.png'))

        # Build ordered paths for the 999 common images
        all_paths = []
        for sid in ALL_SHARED_IDS:
            path = os.path.join(images_dir, f'shared{sid:04d}.png')
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Image not found for shared ID {sid} in {images_dir}")
            all_paths.append(path)

        # Apply deterministic train/test split
        indices = _get_vinken_split_indices(len(all_paths), self.train)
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


class Vinken2025StimulusTrainSet(Vinken2025StimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), Vinken2025StimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=True,
        )


class Vinken2025StimulusTestSet(Vinken2025StimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), Vinken2025StimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=False,
        )


class Vinken2025Assembly(BaseDataset):
    """
    Macaque ephys assembly for Vinken et al. 2025 (PNAS).

    5 macaques recorded with Utah/FMA arrays viewing NSD shared1000 images:
        V1:  Anthony (34 ch)
        cIT: OtherGuy (64 ch) + Paul (64 ch) = 128 ch
        aIT: Baby1 (64 ch) + Red (76 ch) = 140 ch

    Firing rates computed from raw spike rasters using the response window
    defined in each monkey's Snfo structure. Rates are z-score normalized
    per channel. Noise ceiling: per-channel reliability of the
    test-image means (split-half on an equal number of repeats per
    image, carried by Spearman-Brown to the harmonic-mean repeat count
    of the test images; ~16-56 reps/image).

    Data source: OSF (https://osf.io/vh2pd/), downloaded as a single zip.

    Caching: Processed data (train/test arrays + ceiling) cached as NPZ.
    First run processes raw spike rasters (~2-5 min depending on region).
    Subsequent runs load instantly from cache.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        region: str = 'V1',
        overwrite: bool = False,
    ):
        super().__init__(root_dir)
        self.region = region
        self.overwrite = overwrite
        self.train_data = None
        self.test_data = None
        self.ceiling = None

    def _download_data(self):
        """
        Download and extract spike data from OSF.

        Downloads nsd_spike_data.zip (~208 MB) from OSF project vh2pd.
        The zip contains 5 monkey directories, each with:
            - Trates_v3.mat: MATLAB workspace with trial metadata
            - rasters_v3.h5: HDF5 with spike rasters

        The OSF URL (https://osf.io/download/237u5/) returns a 302 redirect
        to Cloudflare/S3; both wget and requests handle this transparently.
        """
        zip_fname = 'nsd_spike_data.zip'
        zip_path = os.path.join(self.root_dir, zip_fname)
        data_dir = os.path.join(self.root_dir, 'nsd_spike_data')

        if not os.path.isdir(data_dir) or self.overwrite:
            os.makedirs(self.root_dir, exist_ok=True)
            print("Downloading Vinken 2025 spike data from OSF (~208 MB)...")
            self.fetch(
                source=VINKEN_DATA_URL,
                filename=zip_fname,
                force_download=self.overwrite,
            )
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(path=self.root_dir)

        return data_dir

    def prepare_data(self):
        """
        Load ephys data, compute firing rates, ceiling, and train/test split.

        Checks for cached NPZ first. If not found, processes raw spike
        rasters from all monkeys in the requested region.

        Cache format (e.g., processed_V1.npz):
            train_data: (n_train, n_channels) float64
            test_data:  (n_test, n_channels) float64
            ceiling:    (n_channels,) float64, reliability of test_data
        """
        # Check for cached processed data. "_v2": per-channel ceiling
        # for the repeats averaged (v1 caches are not read).
        cache_path = os.path.join(
            self.root_dir, f'processed_{self.region}_v2.npz')
        if os.path.exists(cache_path) and not self.overwrite:
            print(f"Loading cached {self.region} data from {cache_path}")
            d = np.load(cache_path)
            self.train_data = d['train_data']
            self.test_data = d['test_data']
            self.ceiling = d['ceiling']
            return

        # Download raw data from OSF
        data_dir = self._download_data()
        monkeys = REGION_MONKEYS[self.region]

        # Load and process per-monkey data
        print(f"Processing {self.region} monkeys: {monkeys}")
        all_mean = []
        all_reps = []
        for monkey_name in monkeys:
            print(f"  Loading {monkey_name}...")
            monkey_dir = os.path.join(data_dir, monkey_name)
            mean_dict, reps_dict = _load_monkey_data(
                monkey_dir, monkey_name)
            all_mean.append(mean_dict)
            all_reps.append(reps_dict)

        n_images = len(ALL_SHARED_IDS)

        # Build aligned mean-response matrix.
        # Each monkey's mean_dict maps shared_id → (n_channels,).
        # We stack all 999 images in ALL_SHARED_IDS order, then concatenate
        # monkeys along the channel dimension.
        mean_parts = []
        for mean_dict in all_mean:
            arr = np.array([mean_dict[sid] for sid in ALL_SHARED_IDS])
            mean_parts.append(arr)
        mean_response = np.concatenate(mean_parts, axis=1)
        # mean_response shape: (999, total_channels_in_region)

        # Build repetition array for ceiling computation.
        # Find the minimum number of reps across all monkeys and images,
        # then subsample to that minimum for a balanced split-half analysis.
        min_reps = min(
            reps_dict[sid].shape[0]
            for reps_dict in all_reps
            for sid in ALL_SHARED_IDS
        )
        print(f"  Minimum reps per image: {min_reps}")

        # Subsample reps deterministically (seed=42)
        rng = np.random.RandomState(SPLIT_SEED)
        rep_parts = []
        for reps_dict in all_reps:
            part = []
            for sid in ALL_SHARED_IDS:
                reps = reps_dict[sid]
                chosen = rng.choice(reps.shape[0], min_reps, replace=False)
                part.append(reps[chosen])
            # Stack: (min_reps, n_images, n_channels)
            part = np.stack(part, axis=1)
            rep_parts.append(part)

        # Concatenate monkeys along channel axis
        rep_array = np.concatenate(rep_parts, axis=2)
        # rep_array shape: (min_reps, 999, total_channels)

        # Apply deterministic 80/20 train/test split
        train_idx = _get_vinken_split_indices(n_images, train=True)
        test_idx = _get_vinken_split_indices(n_images, train=False)

        # Repeats behind each test-image mean, per monkey, spread over
        # that monkey's channels.
        test_ids = [ALL_SHARED_IDS[i] for i in test_idx]
        n_eff = np.concatenate([
            np.full(mean_dict[test_ids[0]].shape[0], harmonic_mean_reps(
                [reps_dict[sid].shape[0] for sid in test_ids]))
            for mean_dict, reps_dict in zip(all_mean, all_reps)
        ])

        # Reliability of the test-image means (50 random splits)
        self.ceiling = reliability_of_mean(rep_array, n_eff, n_splits=50)
        print(f"  Noise ceiling ({self.region}): median "
              f"{np.median(self.ceiling):.4f} at "
              f"{np.median(n_eff):.1f} reps (split-half on {min_reps})")
        self.train_data = mean_response[train_idx]
        self.test_data = mean_response[test_idx]

        # Cache results for fast subsequent loads
        np.savez_compressed(
            cache_path,
            train_data=self.train_data,
            test_data=self.test_data,
            ceiling=self.ceiling,
        )
        print(f"  Cached to {cache_path}")

    def get_assembly(self, train: bool = True):
        if self.train_data is None:
            self.prepare_data()
        data = self.train_data if train else self.test_data
        return data, self.ceiling

    def __len__(self):
        return len(ALL_SHARED_IDS)

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")


class Vinken2025AssemblyV1(Vinken2025Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), Vinken2025Assembly.__name__)
        super().__init__(root_dir=root, region='V1', **kwargs)


class Vinken2025AssemblyCIT(Vinken2025Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), Vinken2025Assembly.__name__)
        super().__init__(root_dir=root, region='cIT', **kwargs)


class Vinken2025AssemblyAIT(Vinken2025Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), Vinken2025Assembly.__name__)
        super().__init__(root_dir=root, region='aIT', **kwargs)
