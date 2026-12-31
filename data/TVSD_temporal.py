import os
import numpy as np
import h5py
from typing import Optional, Union
from sklearn.datasets import get_data_home

from data.base import BaseDataset
from data.utils import split_half_consistency, one_vs_all_consistency


class TVSDSingleTimebinAssembly(BaseDataset):
    """
    Loads TVSD neural assembly for a specific monkey, region, and single timepoint (bin).
    Designed for mapping benchmarks (e.g. V1 @ 25ms -> V1 @ 35ms).
    """

    def __init__(
        self,
        monkey: str,
        region: str,
        timepoint: int,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        train: bool = True,
        mapping_procedure: str = 'split_half',
        ceiling_threshold: float = -1000.0,
        **kwargs
    ):
        # Default root to match TVSD standard location
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), "TVSDAssembly")

        super().__init__(root_dir, **kwargs)
        self.monkey = monkey
        self.region = region
        self.timepoint = timepoint
        self.overwrite = overwrite
        self.train = train
        self.mapping_procedure = mapping_procedure
        self.ceiling_threshold = ceiling_threshold

        self.data: Optional[np.ndarray] = None
        self.ceiling: Optional[np.ndarray] = None

        # Validate inputs
        if self.monkey not in ['monkeyF', 'monkeyN']:
            raise ValueError("monkey must be 'monkeyF' or 'monkeyN'")
        if self.region not in ['V1', 'V4', 'IT', 'Full']:
            raise ValueError("region must be one of 'V1', 'V4', 'IT', 'Full'")

        # Load data immediately
        self.prepare_data(train=self.train)

    def _check_files_exists(self, path):
        return os.path.exists(path)

    def _get_channels_for_region(self):
        regions_to_channels = {
            'monkeyN': {
                'V1': (0, 512),
                'V4': (512, 768),
                'IT': (768, 1024),
                'Full': (0, 1024),
            },
            'monkeyF': {
                'V1': (0, 512),
                'IT': (512, 832),
                'V4': (832, 1024),
                'Full': (0, 1024)
            }
        }
        return regions_to_channels[self.monkey][self.region]

    def prepare_data(self, train: bool = True):
        # Data is stored in '10msBins' folder structure
        localdir = "10msBins"
        assembly_path_root = os.path.join(self.root_dir, localdir)

        # Download if necessary (reusing GCS path from main TVSD logic)
        if not self._check_files_exists(assembly_path_root) or self.overwrite:
            direc = "gs://bbscore_datasets/TVSDAssembly"
            gcs_path = f"{direc}/{localdir}.zip"
            self.fetch_and_extract(
                source=gcs_path,
                force_download=self.overwrite,
                target_dir=self.root_dir,
                format="zip",
                delete_archive=False,
            )

        # Path: root/10msBins/{timepoint}/{monkey}/THINGS_normMUA.mat
        file_path = os.path.join(
            assembly_path_root,
            str(self.timepoint),
            self.monkey,
            'THINGS_normMUA.mat'
        )

        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Neural data not found for timepoint {self.timepoint} at {file_path}"
            )

        start, end = self._get_channels_for_region()

        with h5py.File(file_path, 'r') as f:
            if train:
                # Shape: (N_images, N_neurons)
                raw_data = f['train_MUA'][:, start:end]
            else:
                raw_data = f['test_MUA'][:, start:end]

            # Ceiling calculation (always from test repetitions)
            reps_data = f['test_MUA_reps'][:, :, start:end]

        compute_ceiling_fn = (
            split_half_consistency
            if self.mapping_procedure == 'split_half'
            else one_vs_all_consistency
        )

        # Calculate ceiling per neuron
        ceiling_val = compute_ceiling_fn(reps_data)

        # Filter neurons based on ceiling quality
        mask = ceiling_val >= self.ceiling_threshold

        self.data = raw_data[:, mask]
        self.ceiling = ceiling_val[mask]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]

    def get_assembly(self, train: bool = True):
        """
        Returns (data, ceiling) tuple required by AssemblyBenchmarkScorer.
        """
        # Ensure correct split is loaded
        if self.train != train:
            self.train = train
            self.prepare_data(train)
        return self.data, self.ceiling
