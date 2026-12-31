import os
import torch
import boto3
import numpy as np
import xarray as xr
import pandas as pd

from PIL import Image
from typing import Optional, Callable
from sklearn.datasets import get_data_home
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import NoCredentialsError, ClientError

from data.base import BaseDataset
from data.utils import (average_repetition, coords_for_dim,
                        harmonic_mean_reps, reliability_of_mean)


class MajajHong2015StimulusSet(BaseDataset):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        preprocess: Optional[Callable] = None,
        overwrite: bool = False,
    ):
        super().__init__(root_dir)
        self.overwrite = overwrite
        self.preprocess = preprocess
        self.image_paths = self._load_image_paths()

    def _check_files_exists(self, stimulus_path, metadata_path):
        return os.path.exists(stimulus_path) and os.path.exists(metadata_path)

    def fetch(
        self,
        source: str,
        target_dir: Optional[str] = None,
        filename: Optional[str] = None,
        force_download: bool = False,
        **kwargs,
    ):
        if target_dir is None:
            target_dir = self.root_dir
        os.makedirs(target_dir, exist_ok=True)

        filepath = os.path.join(target_dir, filename)

        if os.path.exists(filepath) and not force_download:
            print(f"File already exists at {filepath}")
            return filepath

        print(f"Downloading {source} to {target_dir} using S3...")

        # Parse bucket/key
        path_parts = source.split('//')[1].split('/', 1)
        bucket_name = path_parts[0]
        s3_key = path_parts[1] if len(path_parts) > 1 else ''

        # Configure boto3 client
        s3_client = boto3.client('s3',
                                 config=Config(signature_version=UNSIGNED))

        try:
            filepath = os.path.join(
                target_dir, filename or s3_key.split('/')[-1]
            )
            s3_client.download_file(bucket_name, s3_key, filepath)
            return filepath
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                raise FileNotFoundError(
                    f"The specified S3 object does not exist: {source}"
                )
            else:
                raise
        except NoCredentialsError:
            raise Exception("AWS credentials not available.")
        except Exception as e:
            raise Exception(f"Error during S3 download: {e}")

    def _load_image_paths(self):
        bucket = "brainscore-storage"
        foldername = "brainio-brainscore"

        stimulus_path = os.path.join(
            self.root_dir, 'stimulus_hvm-public.zip'
        )
        metadata_path = os.path.join(
            self.root_dir, 'stimulus_hvm-public.csv'
        )

        if not self._check_files_exists(stimulus_path, metadata_path) \
           or self.overwrite:
            for path in [stimulus_path, metadata_path]:
                direc = f"s3://{bucket}/{foldername}"
                self.s3_path = f"{direc}/{os.path.basename(path)}"

                download_path = self.fetch(
                    source=self.s3_path,
                    filename=os.path.basename(path),
                    method='s3',
                    force_download=self.overwrite,
                )

                if path == stimulus_path:
                    self.extract(
                        filepath=download_path,
                        extract_dir=self.root_dir,
                        format="zip",
                        delete_archive=False,
                    )

        assert self._check_files_exists(stimulus_path, metadata_path)

        data = pd.read_csv(metadata_path)
        data = data.sort_values(by="image_id").reset_index(drop=True)
        return [os.path.join(
            self.root_dir, "stimulus_hvm-public", fname
        ) for fname in data["image_file_name"]]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        if self.preprocess:
            image = self.preprocess(image)
        return image


class MajajHong2015Assembly(BaseDataset):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        region: str = 'V1',
        overwrite: bool = False,
        repetition: bool = False
    ):
        super().__init__(root_dir)
        self.region = region
        self.overwrite = overwrite
        self.data = None
        self.ceiling = None
        self.repetition = repetition

    def _merge_metadata(self, assembly: xr.DataArray, metadata: pd.DataFrame):
        dim_name, index_column = "presentation", "image_id"
        assy = assembly.reset_index(list(assembly.indexes))
        df_of_coords = pd.DataFrame(coords_for_dim(assy, dim_name))
        cols_to_use = metadata.columns.difference(
            df_of_coords.columns.difference([index_column]))
        merged = df_of_coords.merge(
            metadata[cols_to_use], on=index_column, how="left")
        for col in metadata.columns:
            assy[col] = (dim_name, merged[col])
        return assy

    def _check_files_exists(self, *paths):
        return all(os.path.exists(path) for path in paths)

    def _preprocess_assembly(
        self,
        assembly: xr.DataArray,
        metadata: pd.DataFrame
    ):
        assembly = self._merge_metadata(assembly, metadata)
        assembly = assembly.squeeze("time_bin")
        mask = (assembly.region == self.region).compute()
        assembly = assembly[mask]
        assembly['region'] = 'neuroid', [
            self.region] * len(assembly['neuroid'])
        assembly = assembly.transpose('presentation', 'neuroid')
        return assembly

    def fetch_single_s3(
        self,
        source: str,
        target_dir: Optional[str] = None,
        filename: Optional[str] = None,
        force_download: bool = False,
        **kwargs,
    ):
        if target_dir is None:
            target_dir = self.root_dir
        os.makedirs(target_dir, exist_ok=True)

        filepath = os.path.join(target_dir, filename)

        if os.path.exists(filepath) and not force_download:
            print(f"File already exists at {filepath}")
            return filepath

        print(f"Downloading {source} to {target_dir} using S3...")

        # Parse bucket/key
        path_parts = source.split('//')[1].split('/', 1)
        bucket_name = path_parts[0]
        s3_key = path_parts[1] if len(path_parts) > 1 else ''

        # Configure boto3 client
        s3_client = boto3.client('s3',
                                 config=Config(signature_version=UNSIGNED))

        try:
            filepath = os.path.join(
                target_dir, filename or s3_key.split('/')[-1]
            )
            s3_client.download_file(bucket_name, s3_key, filepath)
            return filepath
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                raise FileNotFoundError(
                    f"The specified S3 object does not exist: {source}"
                )
            else:
                raise
        except NoCredentialsError:
            raise Exception("AWS credentials not available.")
        except Exception as e:
            raise Exception(f"Error during S3 download: {e}")

    def prepare_data(self):
        assembly_path = os.path.join(
            self.root_dir, 'assy_dicarlo_MajajHong2015_public.nc'
        )
        metadata_path = os.path.join(
            self.root_dir, 'stimulus_hvm-public.csv'
        )

        if not self._check_files_exists(assembly_path, metadata_path) \
           or self.overwrite:
            for path in [assembly_path, metadata_path]:
                direc = "s3://brainscore-storage/brainio-brainscore"
                s3_path = f"{direc}/{os.path.basename(path)}"
                self.fetch_single_s3(
                    source=s3_path,
                    filename=os.path.basename(path),
                    method='s3',
                    force_download=self.overwrite,
                )

        assert self._check_files_exists(assembly_path, metadata_path)

        # Use h5netcdf engine instead of netcdf4 to avoid HDF5/CUDA conflicts
        arr = xr.open_dataarray(assembly_path, engine='h5netcdf').load()
        metadata = pd.read_csv(metadata_path)
        assembly_repetition = self._preprocess_assembly(arr, metadata)
        assembly_repetition = assembly_repetition.sortby('image_id')
        self.ceiling = self._ceiling_from_repeats(assembly_repetition)
        assembly_repetition = assembly_repetition.chunk({'presentation': 1000})
        if not self.repetition:
            self.data = average_repetition(assembly_repetition)
            self.stratification_labels = [
                coords[-6] for coords in self.data["multi_group"].values
            ]
        else:
            data = assembly_repetition.set_index(
                presentation=["image_id", "repetition"])
            data = data.unstack("presentation")
            self.data = data.transpose(
                "image_id", "repetition", "neuroid").fillna(0)
            average_assembly = average_repetition(assembly_repetition)
            self.stratification_labels = [
                coords[-6] for coords in average_assembly["multi_group"].values
            ]

    @staticmethod
    def _ceiling_from_repeats(assembly: xr.DataArray):
        """Reliability of each neuron's repeat mean, in data order.

        Computed here from the repeats, so it follows the neuron order
        of the data (the old stored file listed neurons sorted by id).
        Repeat counts vary by image; the target averages all of them,
        so the split-half on the shared minimum is carried to the
        harmonic mean count. The minimum is a random subset of each
        image's repeats: the first ones in file order are not a fair
        sample. Both modes get this ceiling.
        """
        rng = np.random.default_rng(42)
        values = np.asarray(assembly.values, dtype=np.float64)
        _, inverse, counts = np.unique(
            assembly['image_id'].values, return_inverse=True,
            return_counts=True)
        m = counts.min()
        order = np.lexsort((rng.random(len(inverse)), inverse))
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        rank = np.empty(len(inverse), dtype=np.int64)
        rank[order] = np.arange(len(inverse)) - np.repeat(starts, counts)
        keep = rank < m
        reps = np.empty((m, len(counts), values.shape[1]))
        reps[rank[keep], inverse[keep]] = values[keep]
        return reliability_of_mean(
            reps, harmonic_mean_reps(counts), n_splits=50, rng=rng)

    def _get_by_image_id(self, assembly: xr.DataArray, image_id):
        multi_coords = assembly.coords['multi_group'].values
        mask = [mc.values[0] == image_id for mc in multi_coords]
        return assembly.isel(multi_group=mask)

    def get_assembly(self):
        if not self.data or not self.ceiling:
            self.prepare_data()
        return self.data.values, self.ceiling, self.stratification_labels

    def __len__(self):
        return self.data.shape[1]

    def __getitem__(self, idx):
        if not self.data or not self.ceiling:
            self.prepare_data()
        return self.data[idx], self.ceiling, self.stratification_labels


class MajajHong2015AssemblyV4(MajajHong2015Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), MajajHong2015Assembly.__name__
        )
        super().__init__(root_dir=root, region='V4', **kwargs)


class MajajHong2015AssemblyIT(MajajHong2015Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), MajajHong2015Assembly.__name__
        )
        super().__init__(root_dir=root, region='IT', **kwargs)


class MajajHong2015AssemblyV4WithRepetition(MajajHong2015Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), MajajHong2015Assembly.__name__
        )
        super().__init__(root_dir=root, region='V4', repetition=True, **kwargs)


class MajajHong2015AssemblyITWithRepetition(MajajHong2015Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), MajajHong2015Assembly.__name__
        )
        super().__init__(root_dir=root, region='IT', repetition=True, **kwargs)
