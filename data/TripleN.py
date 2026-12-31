import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from typing import Optional, Callable, Union, List
from sklearn.datasets import get_data_home

from data.base import BaseDataset

GCS_STIMULI = "gs://bbscore_datasets/TripleNStimulusSet"
GCS_ASSEMBLY = "gs://bbscore_datasets/TripleNAssembly"
MONKEYS = ['M1', 'M2', 'M3', 'M4', 'M5']
REGIONS = ['V1', 'V2', 'V4', 'IT']


class TripleNStimulusSet(BaseDataset):
    """
    Triple-N: Neuropixels recordings from macaque V1, V2, V4 and IT
    (5 monkeys, 90 sessions) to the 1,000 NSD shared images
    (Li et al., Nature Neuroscience 2026; doi:10.57760/sciencedb.33556).

    Images are the 227 x 227 bitmaps the monkeys saw, listed in the order
    of NSDStimulusSet (stimuli.tsv, matched by pixels), so the 10-fold
    cross-validation folds are the same as in the NSD Shared benchmarks.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = root_dir or os.path.join(
            get_data_home(), TripleNStimulusSet.__name__
        )
        super().__init__(root)
        self.overwrite = overwrite
        self.preprocess = preprocess
        self.image_paths = self._load_image_paths()

    def _check_files_exists(self, *paths):
        return all(os.path.exists(path) for path in paths)

    def _load_image_paths(self):
        stimulus_path = os.path.join(self.root_dir, 'images.zip')
        metadata_path = os.path.join(self.root_dir, 'stimuli.tsv')
        image_dir = os.path.join(self.root_dir, 'images')

        if not self._check_files_exists(stimulus_path, metadata_path) \
           or self.overwrite:
            for path in [stimulus_path, metadata_path]:
                self.fetch(
                    source=f"{GCS_STIMULI}/{os.path.basename(path)}",
                    force_download=self.overwrite,
                )

        if not self._check_files_exists(image_dir) or self.overwrite:
            self.extract(
                filepath=stimulus_path,
                extract_dir=self.root_dir,
                format="zip",
                delete_archive=False,
            )

        assert self._check_files_exists(stimulus_path, metadata_path,
                                        image_dir)

        stimuli = pd.read_csv(metadata_path, sep='\t')
        return [os.path.join(self.root_dir, 'images', f)
                for f in stimuli['filename']]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.preprocess:
            image = self.preprocess(image)
        return image


class TripleNAssembly(BaseDataset):
    """
    Per-unit responses of Triple-N, shape (1000 images, n_units).

    Response = the authors' response_basic: mean firing rate (Hz), 70-220 ms
    after image onset, averaged over repeats. Ceiling = the authors'
    reliability_basic: split-half reliability, Spearman-Brown corrected
    (0 for the 8 near-silent units where it is undefined).

    Normalization: the file stores rates in Hz. The loader rescales each
    unit to mean 0 and SD 1 over the 1,000 images, like the per-channel
    normalization of TVSD. Without it, high-rate units dominate
    population measures such as RSA. TVSD computes the SD over single
    trials; the Triple-N release has only per-image means, so the SD
    here is over images. The ceiling is a correlation and is unchanged.

    A unit belongs to an area when its depth lies in one of the depth
    ranges the authors give for its session (exclude_area.xls). Units
    outside every range, and the one session the authors label 'V12',
    are in the file but in no region. Units with the same response to
    every image (one IT unit) are left out.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        region: str = 'IT',
        overwrite: bool = False,
        monkey: Optional[Union[str, List[str]]] = None,
    ):
        root = root_dir or os.path.join(
            get_data_home(), TripleNAssembly.__name__
        )
        super().__init__(root)
        if region not in REGIONS:
            raise ValueError(f"Invalid region. Must be one of {REGIONS}.")
        self.region = region
        self.overwrite = overwrite
        self.data, self.ceiling = None, None
        # leaving threshold very low to not break flow of experiments
        self.ceiling_threshold = -1000.0

        if monkey is None:
            self.monkeys = MONKEYS
        elif isinstance(monkey, str):
            if monkey not in MONKEYS:
                raise ValueError(
                    f"Invalid monkey identifier. Must be one of {MONKEYS}.")
            self.monkeys = [monkey]
        elif isinstance(monkey, list):
            if not all(m in MONKEYS for m in monkey):
                raise ValueError(
                    f"Invalid monkey identifier in list. Must be in {MONKEYS}.")
            self.monkeys = monkey
        else:
            raise TypeError(
                "'monkey' must be a string, a list of strings, or None.")

    def _check_files_exists(self, *paths):
        return all(os.path.exists(path) for path in paths)

    def _unit_mask(self, z, responses):
        mask = z['region'] == self.region
        # One IT unit never fires on any image; its correlation is undefined
        # and the flat-target fallback of the Pearson scorer would give it 1.
        varies = responses.max(axis=0) > responses.min(axis=0)
        return mask & np.isin(z['monkey'], self.monkeys) & varies

    @staticmethod
    def _normalize(responses):
        # Each unit to mean 0 and SD 1 over the 1,000 images, like the
        # per-channel normalization of TVSD (see class docstring).
        r = responses.astype(np.float64)
        r = (r - r.mean(axis=0)) / r.std(axis=0, ddof=1)
        return r.astype(np.float32)

    def prepare_data(self):
        assembly_path = os.path.join(self.root_dir, 'TripleN.npz')

        if not self._check_files_exists(assembly_path) or self.overwrite:
            self.fetch(
                source=f"{GCS_ASSEMBLY}/TripleN.npz",
                force_download=self.overwrite,
            )

        assert self._check_files_exists(assembly_path)

        z = np.load(assembly_path)
        responses = z['responses']
        mask = self._unit_mask(z, responses)
        if not mask.any():
            raise ValueError(
                f"No units for region {self.region} in monkeys {self.monkeys}.")
        data = self._normalize(responses[:, mask])
        ceiling = z['ceiling'][mask]

        # --- apply ceiling threshold ---
        keep = ceiling >= self.ceiling_threshold
        self.data, self.ceiling = data[:, keep], ceiling[keep]

    def get_assembly(self, train: bool = True):
        # One set of 1,000 images, split by k-fold cross-validation
        # downstream; `train` is accepted for API compatibility.
        if self.data is None or self.ceiling is None:
            self.prepare_data()
        return self.data, self.ceiling

    def __len__(self):
        return self.data.shape[1]

    def __getitem__(self, idx):
        raise NotImplementedError("Indexing not supported.")


class TripleNAssemblyV1(TripleNAssembly):
    def __init__(self, **kwargs):
        super().__init__(region='V1', **kwargs)


class TripleNAssemblyV2(TripleNAssembly):
    def __init__(self, **kwargs):
        super().__init__(region='V2', **kwargs)


class TripleNAssemblyV4(TripleNAssembly):
    def __init__(self, **kwargs):
        super().__init__(region='V4', **kwargs)


class TripleNAssemblyIT(TripleNAssembly):
    def __init__(self, **kwargs):
        super().__init__(region='IT', **kwargs)
