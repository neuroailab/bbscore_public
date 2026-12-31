import h5py
import nibabel as nib
import numpy as np
import os
import pickle
import requests
import scipy.io
import zipfile

from collections import defaultdict
from PIL import Image
from sklearn.datasets import get_data_home
from typing import Optional, Callable, Union, List

from data.base import BaseDataset
from data.NSDShared import NSDAssembly
from data.utils import reliability_of_mean


# ── Constants ────────────────────────────────────────────────────────
# Only the 220 shared images are available in the public HDF5 and
# are consistent across all subjects. The preprocessing script filters
# betas to match these 220 shared images.
N_SYNTHETIC = 220
N_SYNTHETIC_TOTAL = 284

# Synthetic images on NSD S3 bucket (public, anonymous access)
SYNTHETIC_IMAGES_URL = (
    "gs://bbscore_datasets/NSDSynthetic/nsdsynthetic_images.zip"
)

# Per-subject preprocessed synthetic betas on GCS
# Format matches NSD PKL: brain_data, voxel_metadata
SYNTHETIC_BETAS_URL = (
    "gs://bbscore_datasets/NSDSynthetic/"
)

# NSD S3 base URL (public, anonymous access) for raw data
NSD_S3_BASE = "https://natural-scenes-dataset.s3.amazonaws.com"

# Raw data URL templates for per-subject preprocessing
# Betas: HDF5 with key 'betas', shape (n_trials, n_vertices), int16
BETA_URL_TEMPLATE = (
    f"{NSD_S3_BASE}/nsddata_betas/ppdata/{{subj}}/nativesurface/"
    "nsdsyntheticbetas_fithrf_GLMdenoise_RR/{hemi}.betas_nsdsynthetic.hdf5"
)
# Nsdgeneral ROI mask: MGZ with shape (n_vertices, 1, 1), nonzero = in ROI
MASK_URL_TEMPLATE = (
    f"{NSD_S3_BASE}/nsddata/freesurfer/{{subj}}/label/"
    "{hemi}.nsdgeneral.mgz"
)
# Experiment design: masterordering maps trial index -> image ID (1-indexed)
EXPDESIGN_URL = (
    f"{NSD_S3_BASE}/nsddata/experiments/nsdsynthetic/"
    "nsdsynthetic_expdesign.mat"
)

# Default ncsnr threshold (same as NSD)
NCSNR_THRESHOLD = 0.2


class NSDSyntheticStimulusSet(BaseDataset):
    """220 shared synthetic images from NSD-Synthetic (Gifford et al. 2026).

    Categories: noise, natural scenes, manipulated scenes, contrast
    modulation, phase-coherence modulation, single words, spiral
    gratings, chromatic noise.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        super().__init__(root_dir)
        self.overwrite = overwrite
        self.preprocess = preprocess
        self.image_paths = None

    def _prepare_images(self):
        """Download and index the 220 shared synthetic images."""
        zip_fname = 'nsdsynthetic_images.zip'
        zip_path = os.path.join(self.root_dir, zip_fname)
        images_dir = os.path.join(self.root_dir, 'images')

        if not os.path.isdir(images_dir) or self.overwrite:
            os.makedirs(self.root_dir, exist_ok=True)
            self.fetch(
                source=SYNTHETIC_IMAGES_URL,
                filename=zip_fname,
                force_download=self.overwrite,
            )
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(path=self.root_dir)

        # Images named nsdsynthetic001.png through nsdsynthetic284.png
        self.image_paths = []
        for i in range(1, N_SYNTHETIC + 1):
            path = os.path.join(images_dir, f'nsdsynthetic{i:03d}.png')
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Synthetic image not found: {path}")
            self.image_paths.append(path)

    def __len__(self):
        if self.image_paths is None:
            self._prepare_images()
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.image_paths is None:
            self._prepare_images()
        image = Image.open(self.image_paths[idx]).convert('RGB')
        return self.preprocess(image)


class NSDSyntheticAssembly(BaseDataset):
    """
    Assembly for NSD-Synthetic OOD benchmarking.

    Train: NSD shared-1000 fMRI betas (from existing NSD infrastructure).
    Test: NSD-Synthetic fMRI betas (220 shared synthetic images).

    Both use the same subjects, ROI masks, and ncsnr thresholds,
    ensuring voxel alignment between train and test.
    """

    SUBJECTS = ['subj01', 'subj02', 'subj05', 'subj07']

    def __init__(
        self,
        root_dir: Optional[str] = None,
        subjects: Union[str, List[str]] = None,
        regions: Union[str, List[str]] = 'V1',
        overwrite: bool = False,
        ncsnr_threshold: float = NCSNR_THRESHOLD,
    ):
        super().__init__(root_dir)
        if subjects is None:
            subjects = self.SUBJECTS
        if isinstance(subjects, str):
            subjects = [subjects]
        self.subjects = subjects
        self.regions = regions
        self.overwrite = overwrite
        self.ncsnr_threshold = ncsnr_threshold
        self.train_data = None
        self.test_data = None
        self.ceiling = None

        # Internal NSD assembly for training data
        nsd_root = os.path.join(get_data_home(), NSDAssembly.__name__)
        self._nsd = NSDAssembly(
            root_dir=nsd_root,
            subjects=self.subjects,
            regions=self.regions,
            ncsnr_threshold=self.ncsnr_threshold,
        )

    # ── Raw preprocessing helpers ──────────────────────────────────

    @staticmethod
    def _download_file(url, output_path):
        """Download a file from HTTP with progress."""
        resp = requests.get(url, stream=True)
        resp.raise_for_status()
        with open(output_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

    def _load_nsdgeneral_mask(self, subj, hemi):
        """Download and load the nsdgeneral ROI mask for a subject/hemi.

        The mask is a FreeSurfer MGZ file where nonzero vertices belong
        to the nsdgeneral ROI. Returns a boolean array (n_vertices,).
        """
        fname = f'{subj}_{hemi}.nsdgeneral.mgz'
        path = os.path.join(self.root_dir, fname)
        if not os.path.exists(path):
            url = MASK_URL_TEMPLATE.format(subj=subj, hemi=hemi)
            self._download_file(url, path)
        mgz = nib.load(path)
        return mgz.get_fdata().flatten() > 0

    def _load_synthetic_betas(self, subj, hemi):
        """Download and load raw synthetic betas HDF5 for a subject/hemi.

        The HDF5 contains a single 'betas' key with shape
        (n_trials, n_vertices) in int16. Returns float32 array.
        """
        fname = f'{subj}_{hemi}.betas_nsdsynthetic.hdf5'
        path = os.path.join(self.root_dir, fname)
        if not os.path.exists(path):
            url = BETA_URL_TEMPLATE.format(subj=subj, hemi=hemi)
            self._download_file(url, path)
        with h5py.File(path, 'r') as f:
            return f['betas'][:].astype(np.float32)

    def _load_expdesign(self):
        """Download and load the NSD-Synthetic experiment design.

        Returns masterordering: (n_trials,) array mapping trial index
        to image ID (1-indexed, 1-284). Images 1-220 are shared across
        all subjects; 221-284 are subject-specific.
        """
        fname = 'nsdsynthetic_expdesign.mat'
        path = os.path.join(self.root_dir, fname)
        if not os.path.exists(path):
            self._download_file(EXPDESIGN_URL, path)
        expdesign = scipy.io.loadmat(path)
        return expdesign['masterordering'].flatten().astype(int)

    def _preprocess_subject_from_raw(self, subj, nsd_pkl):
        """Preprocess synthetic betas for one subject from raw NSD S3 data.

        Downloads surface betas and nsdgeneral masks directly from the
        NSD S3 bucket, applies the ROI mask, groups trials by image,
        and returns a PKL-format dict matching the preprocessed files.

        Args:
            subj: Subject ID (e.g. 'subj01')
            nsd_pkl: The NSD PKL dict for this subject (for voxel_metadata)

        Returns:
            dict with 'brain_data' and 'voxel_metadata' keys
        """
        print(f"  Preprocessing {subj} from raw NSD S3 data...")

        # Load masks and betas for both hemispheres
        lh_mask = self._load_nsdgeneral_mask(subj, 'lh')
        rh_mask = self._load_nsdgeneral_mask(subj, 'rh')
        lh_betas = self._load_synthetic_betas(subj, 'lh')
        rh_betas = self._load_synthetic_betas(subj, 'rh')

        # Apply nsdgeneral mask: (n_trials, n_vertices) -> (n_trials, n_roi)
        lh_masked = lh_betas[:, lh_mask]
        rh_masked = rh_betas[:, rh_mask]

        # Load experiment design and group trials by shared image ID
        masterordering = self._load_expdesign()
        n_trials = lh_masked.shape[0]
        trial_ids = masterordering[:n_trials]

        # Group trials by image, keeping only shared images (1-220)
        shared_ids = set(range(1, N_SYNTHETIC + 1))
        image_to_trials = defaultdict(list)
        for trial_idx, img_id in enumerate(trial_ids):
            if img_id in shared_ids:
                image_to_trials[img_id].append(trial_idx)

        # Find minimum reps across all shared images
        min_reps = min(len(t) for t in image_to_trials.values())
        sorted_ids = sorted(image_to_trials.keys())

        # Build organized arrays: (n_images, min_reps, n_roi_vertices)
        lh_organized = np.zeros(
            (len(sorted_ids), min_reps, lh_masked.shape[1]), dtype=np.float32)
        rh_organized = np.zeros(
            (len(sorted_ids), min_reps, rh_masked.shape[1]), dtype=np.float32)

        for img_idx, img_id in enumerate(sorted_ids):
            trials = image_to_trials[img_id][:min_reps]
            for rep_idx, trial_idx in enumerate(trials):
                lh_organized[img_idx, rep_idx] = lh_masked[trial_idx]
                rh_organized[img_idx, rep_idx] = rh_masked[trial_idx]

        print(f"    {subj}: lh={lh_organized.shape}, rh={rh_organized.shape}")

        return {
            'brain_data': {
                'test': {'lh': lh_organized, 'rh': rh_organized}
            },
            'voxel_metadata': nsd_pkl['voxel_metadata'],
        }

    # ── Data loading ────────────────────────────────────────────────

    def _download_synthetic_betas(self, subj):
        """Load preprocessed synthetic betas for a subject.

        Default: download preprocessed PKL from GCS (fast).
        Fallback: if GCS download fails, preprocess from raw NSD S3 data.
        """
        fname = f'{subj}_nsdsynthetic.pkl'
        output = os.path.join(self.root_dir, fname)

        if not os.path.exists(output) or self.overwrite:
            os.makedirs(self.root_dir, exist_ok=True)
            try:
                # Try preprocessed PKL from GCS first
                url = SYNTHETIC_BETAS_URL + fname
                self.fetch(
                    source=url,
                    filename=fname,
                    force_download=self.overwrite,
                )
            except Exception as e:
                print(f"  GCS download failed for {subj}: {e}")
                print(f"  Falling back to raw preprocessing from NSD S3...")
                # Download the NSD PKL for voxel_metadata
                nsd_root = os.path.join(get_data_home(), NSDAssembly.__name__)
                nsd_assembly = NSDAssembly(
                    root_dir=nsd_root,
                    subjects=[subj],
                    regions=self.regions,
                    ncsnr_threshold=self.ncsnr_threshold,
                )
                nsd_pkl = nsd_assembly._download_data(subj)
                # Preprocess from raw and save
                result = self._preprocess_subject_from_raw(subj, nsd_pkl)
                with open(output, 'wb') as f:
                    pickle.dump(result, f)
                return result

        return np.load(output, allow_pickle=True)

    def prepare_data(self):
        """Load NSD training betas and synthetic test betas."""
        if isinstance(self.regions, str):
            regions = [self.regions]
        else:
            regions = self.regions

        # ── Training data: NSD shared images ──
        self._nsd.prepare_data(regions)
        self.train_data = self._nsd.test_fmri_data

        # ── Test data: synthetic images ──
        # Process synthetic betas with same ROI/ncsnr as NSD
        all_synthetic = []
        all_ceiling = []
        for subj in self.subjects:
            Y = self._download_synthetic_betas(subj)
            ncsnr_nsdgeneral, nsdgeneral_metadata_df = (
                self._nsd._get_metadata_concat_hemi(Y)
            )

            # Synthetic brain data: same format as NSD PKL
            synthetic_brain = np.concatenate(
                (Y['brain_data']['test']['lh'],
                 Y['brain_data']['test']['rh']),
                axis=2,
            )
            synthetic_brain = synthetic_brain[
                :, :, self._nsd_columns(Y, synthetic_brain.shape[2])]
            # Axis 1 holds the repeats (the first 2 trials of each
            # image); the target is their mean. Each repeat goes
            # through the same voxel selection as NSD.
            reps = np.stack([
                self._nsd._get_data_dict(
                    synthetic_brain[:, r],
                    ncsnr_nsdgeneral,
                    nsdgeneral_metadata_df,
                    regions,
                    verbose=False,
                )[0]
                for r in range(synthetic_brain.shape[1])
            ])
            all_synthetic.append(reps.mean(axis=0))
            # Ceiling from the synthetic repeats themselves. The NSD
            # NCSNR comes from natural images in other sessions; the
            # synthetic images drive different signal variance, so
            # it is not the reliability of this target.
            all_ceiling.append(reliability_of_mean(
                reps, reps.shape[0], rng=np.random.default_rng(0)))

        self.test_data = np.concatenate(all_synthetic, axis=1)
        # Ceiling of the scored (synthetic test) target, returned with
        # both splits: the benchmark takes it from the train call.
        self.ceiling = np.concatenate(all_ceiling, axis=0)

    @staticmethod
    def _nsd_columns(Y, n_columns):
        """Columns of the synthetic betas that NSD's selection indexes.

        The synthetic files hold every nsdgeneral vertex (lh then rh).
        NSD's voxel selection (_get_metadata_concat_hemi) also drops
        vertices whose NCSNR is 0, so those columns are dropped here.
        Files that already hold only the NCSNR > 0 vertices pass
        through unchanged.
        """
        gen, pos = [], []
        for h in ('lh', 'rh'):
            meta = Y['voxel_metadata'][h]
            g = np.asarray(meta[f'{h}.nsdgeneral.label']) == 'nsdgeneral'
            gen.append(g)
            pos.append(np.asarray(meta[f'{h}.ncsnr'])[g] > 0)
        pos = np.concatenate(pos)
        if n_columns == pos.sum():
            return slice(None)
        if n_columns == pos.size:
            return pos
        raise ValueError(
            f"Synthetic betas have {n_columns} columns; expected "
            f"{pos.size} (nsdgeneral) or {pos.sum()} (NCSNR > 0).")

    def get_assembly(self, train: bool = True):
        if self.train_data is None:
            self.prepare_data()
        if train:
            return self.train_data, self.ceiling
        return self.test_data, self.ceiling

    def __len__(self):
        return N_SYNTHETIC

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")


# ── Region-specific subclasses ──────────────────────────────────────

class NSDSyntheticAssemblyV1(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='V1', **kwargs)


class NSDSyntheticAssemblyV2(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='V2', **kwargs)


class NSDSyntheticAssemblyV3(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='V3', **kwargs)


class NSDSyntheticAssemblyV4(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='V4', **kwargs)


class NSDSyntheticAssemblyVentral(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='ventral', **kwargs)


class NSDSyntheticAssemblyLateral(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='lateral', **kwargs)


class NSDSyntheticAssemblyParietal(NSDSyntheticAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NSDSyntheticAssembly.__name__)
        super().__init__(root_dir=root, regions='parietal', **kwargs)
