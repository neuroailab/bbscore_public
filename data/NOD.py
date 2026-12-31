import numpy as np
import os
import zipfile

from PIL import Image
from sklearn.datasets import get_data_home
from typing import Optional, Callable, Union, List

from data.base import BaseDataset
from data.utils import split_half_consistency


# ── Constants ────────────────────────────────────────────────────────
SPLIT_SEED = 42
TEST_FRACTION = 0.2

# GCS download sources (preprocessed from OpenNeuro ds004496)
NOD_DATA_URL = "gs://bbscore_datasets/NOD/nod_betas.npz"
NOD_COCO_URL = "gs://bbscore_datasets/NOD/nod_coco_betas.npz"
NOD_IMAGES_URL = "gs://bbscore_datasets/NOD/nod_images.zip"

# OpenNeuro S3 (raw data, public anonymous access)
OPENNEURO_S3 = "s3://openneuro.org/ds004496"

# Subjects: sub-01 to sub-09 have multiple ImageNet sessions + COCO
# sub-10 to sub-30 have single ImageNet session only
RICH_SUBJECTS = [f'sub-{i:02d}' for i in range(1, 10)]
ALL_SUBJECTS = [f'sub-{i:02d}' for i in range(1, 31)]

# HCP-MMP atlas ROI definitions for 32k fsLR surface
# ROI name -> list of HCP-MMP region labels
ROI_REGIONS = {
    'V1': ['V1'],
    'V2': ['V2'],
    'V3': ['V3'],
    'V4': ['V4'],
    'V8': ['V8'],
    'PIT': ['PIT'],
    'LO': ['LO1', 'LO2', 'LO3'],
    'FFC': ['FFC'],
    'VVC': ['VVC'],
}


def _not_available():
    # The preprocessed NOD files were never put on the bucket, and the
    # script that built them is not in this repository, so the data
    # and their ceiling cannot be checked. NOD is not runnable until
    # both are added.
    raise NotImplementedError(
        "NOD is not available: gs://bbscore_datasets/NOD/ holds no "
        "files, and the script that built them (and their ceiling) "
        "is not in this repository.")


def _get_nod_split_indices(n_images, train):
    """Fixed 80/20 train/test split."""
    rng = np.random.RandomState(SPLIT_SEED)
    indices = np.arange(n_images)
    rng.shuffle(indices)
    split = int(n_images * (1 - TEST_FRACTION))
    return sorted(indices[:split]) if train else sorted(indices[split:])


class NODStimulusSet(BaseDataset):
    """ImageNet stimuli for the NOD benchmark.

    57,120 naturalistic images from ILSVRC2012, organized by synset.
    The images are included in the OpenNeuro deposit.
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
        """Download images and apply train/test split."""
        _not_available()
        zip_fname = 'nod_images.zip'
        zip_path = os.path.join(self.root_dir, zip_fname)
        images_dir = os.path.join(self.root_dir, 'images')

        if not os.path.isdir(images_dir) or self.overwrite:
            os.makedirs(self.root_dir, exist_ok=True)
            self.fetch(
                source=NOD_IMAGES_URL,
                filename=zip_fname,
                force_download=self.overwrite,
            )
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(path=self.root_dir)

        # Load image ordering from assembly data
        npz_fname = 'nod_betas.npz'
        npz_path = os.path.join(self.root_dir, npz_fname)
        if not os.path.exists(npz_path):
            self.fetch(
                source=NOD_DATA_URL,
                filename=npz_fname,
                force_download=False,
            )
        data = np.load(npz_path, allow_pickle=True)
        image_files = data['image_files']  # relative paths

        all_paths = []
        for rel_path in image_files:
            path = os.path.join(images_dir, str(rel_path))
            all_paths.append(path)

        indices = _get_nod_split_indices(len(all_paths), self.train)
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


class NODStimulusTrainSet(NODStimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), NODStimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=True,
        )


class NODStimulusTestSet(NODStimulusSet):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), NODStimulusSet.__name__)
        super().__init__(
            root_dir=root, overwrite=overwrite,
            preprocess=preprocess, train=False,
        )


class NODAssembly(BaseDataset):
    """
    3T fMRI assembly for the NOD (Gong et al. 2023).

    Not runnable: the preprocessed files are not on the bucket and
    their build script is not in the repository (see _not_available).

    30 subjects viewing ImageNet images. Betas from ridge GLM on
    preprocessed CIFTI data (32k fsLR surface). ROIs defined via
    HCP-MMP parcellation.

    The preprocessed NPZ on GCS contains:
      - betas: (n_images, n_voxels) averaged betas for the ROI
      - image_files: (n_images,) stimulus file paths
      - ceiling: (n_voxels,) noise ceiling from COCO repetitions

    Noise ceiling is computed from the COCO data (120 images × 10
    repetitions) for sub-01 to sub-09, using split-half consistency.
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
        """Download preprocessed betas from GCS."""
        _not_available()
        fname = 'nod_betas.npz'
        npz_path = os.path.join(self.root_dir, fname)
        if not os.path.exists(npz_path) or self.overwrite:
            os.makedirs(self.root_dir, exist_ok=True)
            self.fetch(
                source=NOD_DATA_URL,
                filename=fname,
                force_download=self.overwrite,
            )
        return np.load(npz_path, allow_pickle=True)

    def prepare_data(self):
        """Load betas, compute ceiling, and split."""
        data = self._download_data()

        # Region-specific betas
        betas_key = f'betas_{self.region}'
        if betas_key in data:
            betas = data[betas_key]
        else:
            betas = data['betas']

        n_images = betas.shape[0]

        # Ceiling from COCO repetitions (pre-computed)
        ceiling_key = f'ceiling_{self.region}'
        if ceiling_key in data:
            self.ceiling = data[ceiling_key]
        elif 'ceiling' in data:
            self.ceiling = data['ceiling']
        else:
            self.ceiling = np.ones(betas.shape[1])

        # Train/test split
        train_idx = _get_nod_split_indices(n_images, train=True)
        test_idx = _get_nod_split_indices(n_images, train=False)
        self.train_data = betas[train_idx]
        self.test_data = betas[test_idx]

    def get_assembly(self, train: bool = True):
        if self.train_data is None:
            self.prepare_data()
        data = self.train_data if train else self.test_data
        return data, self.ceiling

    def __len__(self):
        return self._download_data()['image_files'].shape[0]

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")


# ── Region-specific subclasses ──────────────────────────────────────

class NODAssemblyV1(NODAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NODAssembly.__name__)
        super().__init__(root_dir=root, region='V1', **kwargs)


class NODAssemblyV2(NODAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NODAssembly.__name__)
        super().__init__(root_dir=root, region='V2', **kwargs)


class NODAssemblyV3(NODAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NODAssembly.__name__)
        super().__init__(root_dir=root, region='V3', **kwargs)


class NODAssemblyV4(NODAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NODAssembly.__name__)
        super().__init__(root_dir=root, region='V4', **kwargs)


class NODAssemblyIT(NODAssembly):
    def __init__(self, **kwargs):
        root = os.path.join(get_data_home(), NODAssembly.__name__)
        super().__init__(root_dir=root, region='IT', **kwargs)
