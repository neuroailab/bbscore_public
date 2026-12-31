import os
import numpy as np
import h5py
from typing import Optional, List
from sklearn.datasets import get_data_home

from data.base import BaseDataset
from data.utils import split_half_consistency, one_vs_all_consistency


class TVSDHistoryAssembly(BaseDataset):
    """
    Loads a sequence of TVSD neural timebins for a specific monkey and region.
    Used for Single-Timepoint Cumulative History benchmarks (0..t -> t+1).
    Input is zero-padded on the LEFT to a fixed size of 17 bins.
    """

    def __init__(
        self,
        monkey: str,
        region: str,
        target_timepoint: int,
        max_history_bins: int = 17,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        train: bool = True,
        mapping_procedure: str = 'split_half',
        ceiling_threshold: float = -1000.0,
        **kwargs
    ):
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), "TVSDAssembly")

        super().__init__(root_dir, **kwargs)
        self.monkey = monkey
        self.region = region
        self.target_timepoint = target_timepoint
        self.max_history_bins = max_history_bins
        self.overwrite = overwrite
        self.train = train
        self.mapping_procedure = mapping_procedure

        # Start at 25ms, step 10ms
        self.start_time = 25
        self.step = 10

        if self.monkey not in ['monkeyF', 'monkeyN']:
            raise ValueError("monkey must be 'monkeyF' or 'monkeyN'")
        if self.region not in ['Full', 'V1', 'V4', 'IT']:
            raise ValueError("Region must be Full, V1, V4, or IT")

        self.data: Optional[np.ndarray] = None
        self.ceiling: Optional[np.ndarray] = None

        self.prepare_data(train=self.train)

    def _check_files_exists(self, path):
        return os.path.exists(path)

    def _get_channels_for_region(self):
        regions_to_channels = {
            'monkeyN': {'V1': (0, 512), 'V4': (512, 768), 'IT': (768, 1024), 'Full': (0, 1024)},
            'monkeyF': {'V1': (0, 512), 'IT': (512, 832), 'V4': (832, 1024), 'Full': (0, 1024)}
        }
        return regions_to_channels[self.monkey][self.region]

    def _load_single_bin(self, timepoint, train, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Missing data for {timepoint}ms at {file_path}")
        with h5py.File(file_path, 'r') as f:
            key = 'train_MUA' if train else 'test_MUA'
            return f[key][:, start_ch:end_ch]

    def prepare_data(self, train: bool = True):
        localdir = "10msBins"
        assembly_path_root = os.path.join(self.root_dir, localdir)

        if not self._check_files_exists(assembly_path_root) or self.overwrite:
            direc = "gs://bbscore_datasets/TVSDAssembly"
            gcs_path = f"{direc}/{localdir}.zip"
            self.fetch_and_extract(source=gcs_path, force_download=self.overwrite,
                                   target_dir=self.root_dir, format="zip", delete_archive=False)

        start_ch, end_ch = self._get_channels_for_region()

        # Identify history timepoints [25, 35, ..., target - 10]
        history_timepoints = list(
            range(self.start_time, self.target_timepoint, self.step))
        if not history_timepoints:
            raise ValueError(
                f"No history exists for target time {self.target_timepoint}")

        # Load frames
        history_frames = []
        for t in history_timepoints:
            history_frames.append(self._load_single_bin(
                t, train, assembly_path_root, start_ch, end_ch))

        # Stack -> (N_images, T_actual, N_neurons)
        history_stack = np.stack(history_frames, axis=1)
        n_images, n_actual_bins, n_neurons = history_stack.shape

        # Left Zero Padding
        pad_amt = self.max_history_bins - n_actual_bins
        if pad_amt < 0:
            raise ValueError(
                f"History length ({n_actual_bins}) exceeds max ({self.max_history_bins})")
        if pad_amt > 0:
            # Pad axis 1: ((before, after))
            padding = ((0, 0), (pad_amt, 0), (0, 0))
            history_stack = np.pad(
                history_stack, padding, mode='constant', constant_values=0)

        # Flatten -> (N_images, 17 * N_neurons)
        self.data = history_stack.reshape(n_images, -1)
        # Dummy ceiling for Source
        self.ceiling = np.ones(self.data.shape[1])

    def get_assembly(self, train: bool = True):
        if self.train != train:
            self.train = train
            self.prepare_data(train)
        return self.data, self.ceiling

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class TVSDPooledMarkovAssembly(BaseDataset):
    """
    Loads ALL transitions stacked.
    Role 'source': [25, ..., 185]
    Role 'target': [35, ..., 195]
    Result Shape: (N_images * 17, N_neurons)
    """

    def __init__(
        self,
        monkey: str,
        role: str,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        train: bool = True,
        mapping_procedure: str = 'split_half',
        ceiling_threshold: float = -1000.0,
        **kwargs
    ):
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), "TVSDAssembly")
        super().__init__(root_dir, **kwargs)
        self.monkey = monkey
        self.role = role
        self.overwrite = overwrite
        self.train = train
        self.mapping_procedure = mapping_procedure
        self.all_timebins = list(range(25, 200, 10))

        if self.role == 'source':
            self.selected_timebins = self.all_timebins[:-1]
        elif self.role == 'target':
            self.selected_timebins = self.all_timebins[1:]
        else:
            raise ValueError("role must be 'source' or 'target'")

        self.data: Optional[np.ndarray] = None
        self.ceiling: Optional[np.ndarray] = None
        self.prepare_data(train=self.train)

    def _check_files_exists(self, path):
        return os.path.exists(path)

    def _get_channels_for_region(self):
        # Always Full region for pooled
        regions_to_channels = {'monkeyN': (0, 1024), 'monkeyF': (0, 1024)}
        return regions_to_channels[self.monkey]

    def _load_single_bin(self, timepoint, train, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing data for {timepoint}ms")
        with h5py.File(file_path, 'r') as f:
            key = 'train_MUA' if train else 'test_MUA'
            return f[key][:, start_ch:end_ch]

    def _load_reps_single_bin(self, timepoint, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        with h5py.File(file_path, 'r') as f:
            return f['test_MUA_reps'][:, :, start_ch:end_ch]

    def prepare_data(self, train: bool = True):
        localdir = "10msBins"
        assembly_path_root = os.path.join(self.root_dir, localdir)
        if not self._check_files_exists(assembly_path_root) or self.overwrite:
            self.fetch_and_extract(source=f"gs://bbscore_datasets/TVSDAssembly/{localdir}.zip",
                                   force_download=self.overwrite, target_dir=self.root_dir, format="zip", delete_archive=False)

        start_ch, end_ch = self._get_channels_for_region()

        frames = [self._load_single_bin(
            t, train, assembly_path_root, start_ch, end_ch) for t in self.selected_timebins]

        # Stack -> (N_images, N_transitions, N_neurons)
        stack = np.stack(frames, axis=1)
        n_images, n_times, n_neurons = stack.shape

        # Flatten -> (N_images * N_transitions, N_neurons)
        # Order: Image 0 Trans 0, Image 0 Trans 1...
        self.data = stack.reshape(n_images * n_times, n_neurons)

        if not train and self.role == 'target':
            reps_frames = [self._load_reps_single_bin(
                t, assembly_path_root, start_ch, end_ch) for t in self.selected_timebins]
            # (N_reps, N_images, N_times, N_neurons)
            reps_stack = np.stack(reps_frames, axis=2)
            reps_pooled = reps_stack.reshape(
                reps_stack.shape[0], -1, n_neurons)

            compute_ceiling_fn = split_half_consistency if self.mapping_procedure == 'split_half' else one_vs_all_consistency
            self.ceiling = compute_ceiling_fn(reps_pooled)
        else:
            self.ceiling = np.ones(n_neurons)

    def get_assembly(self, train: bool = True):
        if self.train != train:
            self.train = train
            self.prepare_data(train)
        return self.data, self.ceiling

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class TVSDPooledHistoryAssembly(BaseDataset):
    """
    Constructs the Source Matrix for 'Pooled Cumulative History'.
    Samples: N_images * 17 transitions.
    Features: 17 * N_neurons (Zero padded history).
    """

    def __init__(
        self,
        monkey: str,
        max_history_bins: int = 17,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        train: bool = True,
        **kwargs
    ):
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), "TVSDAssembly")
        super().__init__(root_dir, **kwargs)
        self.monkey = monkey
        self.max_history_bins = max_history_bins
        self.overwrite = overwrite
        self.train = train

        # Inputs cover timepoints [25, ..., 185]
        self.all_timebins = list(range(25, 200, 10))[:-1]
        self.num_transitions = len(self.all_timebins)  # 17

        self.data: Optional[np.ndarray] = None
        self.ceiling: Optional[np.ndarray] = None
        self.prepare_data(train=self.train)

    def _check_files_exists(self, path):
        return os.path.exists(path)

    def _get_channels_for_region(self):
        return {'monkeyN': (0, 1024), 'monkeyF': (0, 1024)}[self.monkey]

    def _load_single_bin(self, timepoint, train, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing data for {timepoint}ms")
        with h5py.File(file_path, 'r') as f:
            key = 'train_MUA' if train else 'test_MUA'
            return f[key][:, start_ch:end_ch]

    def prepare_data(self, train: bool = True):
        localdir = "10msBins"
        assembly_path_root = os.path.join(self.root_dir, localdir)
        if not self._check_files_exists(assembly_path_root) or self.overwrite:
            self.fetch_and_extract(source=f"gs://bbscore_datasets/TVSDAssembly/{localdir}.zip",
                                   force_download=self.overwrite, target_dir=self.root_dir, format="zip", delete_archive=False)

        start_ch, end_ch = self._get_channels_for_region()
        n_neurons = end_ch - start_ch

        # 1. Load All Inputs [25...185]
        frames = [self._load_single_bin(
            t, train, assembly_path_root, start_ch, end_ch) for t in self.all_timebins]
        raw_stack = np.stack(frames, axis=1)  # (N_images, 17, 1024)
        n_images = raw_stack.shape[0]

        # 2. Construct 3D X (Float32 to save RAM)
        X_3d = np.zeros(
            (n_images, self.num_transitions, self.max_history_bins * n_neurons),
            dtype=np.float32
        )

        # Fill transitions
        for k in range(self.num_transitions):
            # Input history for transition k: [0...k]
            history_slice = raw_stack[:, 0: k+1, :]
            hist_flat = history_slice.reshape(n_images, -1)
            feat_len = (k+1) * n_neurons
            # Right-align data (Left padding)
            X_3d[:, k, -feat_len:] = hist_flat

        # 3. Flatten Samples to match PooledMarkov
        self.data = X_3d.reshape(-1, self.max_history_bins * n_neurons)
        self.ceiling = np.ones(self.data.shape[1])

    def get_assembly(self, train: bool = True):
        if self.train != train:
            self.train = train
            self.prepare_data(train)
        return self.data, self.ceiling

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class TVSDPooledFixedHistoryAssembly(BaseDataset):
    """
    Base class for Pooled Fixed History (Lag-k).
    Instead of zero-padding early timepoints, this dataset only includes 
    transitions where a full 'history_window' (k) of previous bins exists.

    If history_window = k:
      - Sources are windows of length k: [t-k, ..., t-1]
      - Targets are single bins: [t]
      - Valid t starts at: 25ms + (k * 10ms)

    Args:
        history_window (int): Number of previous timebins to use as history.
    """

    def __init__(
        self,
        monkey: str,
        history_window: int,
        role: str,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        train: bool = True,
        mapping_procedure: str = 'split_half',
        **kwargs
    ):
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), "TVSDAssembly")
        super().__init__(root_dir, **kwargs)

        self.monkey = monkey
        self.history_window = history_window  # k
        self.role = role
        self.overwrite = overwrite
        self.train = train
        self.mapping_procedure = mapping_procedure

        # Full range of available data: 25ms to 195ms
        # Indices: 0 (25ms), 1 (35ms) ... 17 (195ms)
        self.all_timebins = list(range(25, 200, 10))

        # Calculate valid indices based on k
        # If k=3 (requires 3 prev bins), the first valid target is index 3.
        # Index 3 is 25 + 30 = 55ms. (Inputs: 25, 35, 45).
        if self.history_window >= len(self.all_timebins):
            raise ValueError("History window larger than total timebins.")

        # Valid target indices: [k, ..., end]
        self.target_indices = list(
            range(self.history_window, len(self.all_timebins)))

        # Determine actual timebins needed based on role
        if self.role == 'target':
            # Targets are simply the bins at valid indices
            self.selected_timebins = [self.all_timebins[i]
                                      for i in self.target_indices]
        elif self.role == 'source':
            # Source needs data from index 0 up to (last_target_index - 1)
            # Effectively, we need everything except the very last bin potentially,
            # but simpler to just load range(0, max_target_index)
            max_needed = self.target_indices[-1]
            self.selected_timebins = self.all_timebins[0:max_needed]
        else:
            raise ValueError("role must be 'source' or 'target'")

        self.data: Optional[np.ndarray] = None
        self.ceiling: Optional[np.ndarray] = None
        self.prepare_data(train=self.train)

    def _check_files_exists(self, path):
        return os.path.exists(path)

    def _get_channels_for_region(self):
        # Always Full region (1024 channels)
        regions_to_channels = {'monkeyN': (0, 1024), 'monkeyF': (0, 1024)}
        return regions_to_channels[self.monkey]

    def _load_single_bin(self, timepoint, train, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing data for {timepoint}ms")
        with h5py.File(file_path, 'r') as f:
            key = 'train_MUA' if train else 'test_MUA'
            return f[key][:, start_ch:end_ch]

    def _load_reps_single_bin(self, timepoint, assembly_path_root, start_ch, end_ch):
        file_path = os.path.join(assembly_path_root, str(
            timepoint), self.monkey, 'THINGS_normMUA.mat')
        with h5py.File(file_path, 'r') as f:
            return f['test_MUA_reps'][:, :, start_ch:end_ch]

    def prepare_data(self, train: bool = True):
        localdir = "10msBins"
        assembly_path_root = os.path.join(self.root_dir, localdir)
        if not self._check_files_exists(assembly_path_root) or self.overwrite:
            self.fetch_and_extract(source=f"gs://bbscore_datasets/TVSDAssembly/{localdir}.zip",
                                   force_download=self.overwrite, target_dir=self.root_dir, format="zip", delete_archive=False)

        start_ch, end_ch = self._get_channels_for_region()
        n_neurons = end_ch - start_ch

        if self.role == 'target':
            # 1. Load Target Data
            frames = [self._load_single_bin(t, train, assembly_path_root, start_ch, end_ch)
                      for t in self.selected_timebins]

            # Stack -> (N_images, N_transitions, N_neurons)
            stack = np.stack(frames, axis=1)
            n_images, n_transitions, _ = stack.shape

            # Flatten -> (N_images * N_transitions, N_neurons)
            self.data = stack.reshape(n_images * n_transitions, n_neurons)

            # 2. Ceiling for Target (if test)
            if not train:
                reps_frames = [self._load_reps_single_bin(t, assembly_path_root, start_ch, end_ch)
                               for t in self.selected_timebins]
                # (N_reps, N_images, N_transitions, N_neurons)
                reps_stack = np.stack(reps_frames, axis=2)
                reps_pooled = reps_stack.reshape(
                    reps_stack.shape[0], -1, n_neurons)

                compute_ceiling_fn = split_half_consistency if self.mapping_procedure == 'split_half' else one_vs_all_consistency
                self.ceiling = compute_ceiling_fn(reps_pooled)
            else:
                self.ceiling = np.ones(n_neurons)

        elif self.role == 'source':
            # 1. Load All Potential Input Bins [0 ... max_needed]
            # We load everything from 25ms up to the bin just before the last target
            # Note: We need to load bins based on self.all_timebins indices to ensure continuity

            # Load range: index 0 to index (last_target - 1)
            # Actually, to make sliding easy, let's load index 0 to index (last_target - 1)
            # e.g., if target is 17, we need inputs up to 16
            max_idx = self.target_indices[-1]

            source_frames = []
            # We need bins 0 to max_idx-1.
            # Example k=2. Targets indices: [2, 3...]. Target[2] needs Inputs[0,1].
            # Target[max] needs Inputs[max-2, max-1].
            # So we load bins from index 0 to index max_idx - 1.
            input_range = self.all_timebins[0: max_idx]

            for t in input_range:
                source_frames.append(self._load_single_bin(
                    t, train, assembly_path_root, start_ch, end_ch))

            # Stack (N_images, T_total_inputs, N_neurons)
            # T_total_inputs should be at least k + (N_transitions - 1)
            raw_stack = np.stack(source_frames, axis=1)
            n_images = raw_stack.shape[0]

            # 2. Construct Sliding Window Matrix
            # We have N_transitions = len(self.target_indices)
            n_transitions = len(self.target_indices)

            # Output Shape: (N_images, N_transitions, k * N_neurons)
            X_3d = np.zeros(
                (n_images, n_transitions, self.history_window * n_neurons), dtype=np.float32)

            for i, target_idx in enumerate(self.target_indices):
                # The target is at 'target_idx' (in the global 0..17 scale)
                # The inputs are at indices [target_idx - k : target_idx]
                # Since 'raw_stack' starts at global index 0, we can slice directly.

                start_in = target_idx - self.history_window
                end_in = target_idx

                # (N_images, k, N_neurons)
                window = raw_stack[:, start_in:end_in, :]
                window_flat = window.reshape(n_images, -1)

                X_3d[:, i, :] = window_flat

            # 3. Flatten Samples
            self.data = X_3d.reshape(-1, self.history_window * n_neurons)
            self.ceiling = np.ones(self.data.shape[1])

    def get_assembly(self, train: bool = True):
        if self.train != train:
            self.train = train
            self.prepare_data(train)
        return self.data, self.ceiling

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class TVSDPooledLag1Assembly(TVSDPooledFixedHistoryAssembly):
    """
    Pooled History with k=1 (Lag 1).
    Fitting: [t-1] -> t
    Target timebins: 35ms ... 195ms
    Note: This is functionally equivalent to PooledMarkov but follows the FixedHistory API.
    """

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=1, role=role, **kwargs)


class TVSDPooledLag2Assembly(TVSDPooledFixedHistoryAssembly):
    """
    Pooled History with k=2 (Lag 2).
    Fitting: [t-2, t-1] -> t
    Target timebins: 45ms ... 195ms
    """

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=2, role=role, **kwargs)


class TVSDPooledLag3Assembly(TVSDPooledFixedHistoryAssembly):
    """
    Pooled History with k=3 (Lag 3).
    Fitting: [t-3, t-2, t-1] -> t
    Target timebins: 55ms ... 195ms
    """

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=3, role=role, **kwargs)


class TVSDPooledLag4Assembly(TVSDPooledFixedHistoryAssembly):
    """
    Pooled History with k=4 (Lag 4).
    Fitting: [t-4, t-3, t-2, t-1] -> t
    Target timebins: 65ms ... 195ms
    """

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=4, role=role, **kwargs)


class TVSDPooledLag5Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 5: Fitting [t-5...t-1] -> t. Target starts at 75ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=5, role=role, **kwargs)


class TVSDPooledLag6Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 6: Fitting [t-6...t-1] -> t. Target starts at 85ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=6, role=role, **kwargs)


class TVSDPooledLag7Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 7: Fitting [t-7...t-1] -> t. Target starts at 95ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=7, role=role, **kwargs)


class TVSDPooledLag8Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 8: Fitting [t-8...t-1] -> t. Target starts at 105ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=8, role=role, **kwargs)


class TVSDPooledLag9Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 9: Fitting [t-9...t-1] -> t. Target starts at 115ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=9, role=role, **kwargs)


class TVSDPooledLag10Assembly(TVSDPooledFixedHistoryAssembly):
    """Lag 10: Fitting [t-10...t-1] -> t. Target starts at 125ms."""

    def __init__(self, monkey: str, role: str, **kwargs):
        super().__init__(monkey=monkey, history_window=10, role=role, **kwargs)
