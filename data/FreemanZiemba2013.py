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
from data.utils import average_repetition, coords_for_dim


class FreemanZiemba2013StimulusSet(BaseDataset):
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
            self.root_dir, 'stimulus_FreemanZiemba2013_aperture-public.zip'
        )
        metadata_path = os.path.join(
            self.root_dir, 'stimulus_FreemanZiemba2013_aperture-public.csv'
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
            self.root_dir,
            'stimulus_FreemanZiemba2013_aperture-public',
            fname
        ) for fname in data["image_file_name"]]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        if self.preprocess:
            image = self.preprocess(image)
        return image


class FreemanZiemba2013Assembly(BaseDataset):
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

    def _merge_metadata(self, assembly, metadata):
        dim_name, index_column = "presentation", "image_id"
        assy = assembly.reset_index(list(assembly.indexes))
        df_of_coords = pd.DataFrame(coords_for_dim(assy, dim_name))
        cols_to_use = metadata.columns.difference(
            df_of_coords.columns.difference([index_column])
        )
        merged = df_of_coords.merge(metadata[cols_to_use], on=index_column,
                                    how="left")
        for col in metadata.columns:
            assy[col] = (dim_name, merged[col])
        return assy

    def _check_files_exists(self, *paths):
        return all(os.path.exists(path) for path in paths)

    def _preprocess_assembly(
        self,
        assy: xr.DataArray,
        metadata: pd.DataFrame
    ):
        assy = self._merge_metadata(assy, metadata)
        assy = assy.sel(neuroid=assy.region == self.region)
        assy = assy.set_index(neuroid='neuroid_id')
        # assy = assy.stack(neuroid=['neuroid_id'])
        assy['region'] = 'neuroid', [self.region] * len(assy['neuroid'])
        time_window = (50, 200)
        assy = assy.sel(time_bin=[t for t in range(*time_window)])
        assy = assy.mean(dim='time_bin', keep_attrs=True)
        assy = assy \
            .expand_dims('time_bin_start') \
            .expand_dims('time_bin_end')
        assy['time_bin_start'] = [time_window[0]]
        assy['time_bin_end'] = [time_window[1]]
        assy = assy.stack(time_bin=['time_bin_start', 'time_bin_end'])
        assy = assy.squeeze('time_bin')
        assy = assy.transpose('presentation', 'neuroid')
        return assy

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
            self.root_dir, 'assy_movshon_FreemanZiemba2013_public.nc'
        )
        metadata_path = os.path.join(
            self.root_dir, 'stimulus_FreemanZiemba2013_aperture-public.csv'
        )
        ceiling_path = os.path.join(
            self.root_dir, f'ceiling_FreemanZiemba2013{self.region}.npy'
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

        if not self._check_files_exists(ceiling_path) or self.overwrite:
            direc = "gs://bbscore_datasets/FreemanZiemba2013Assembly"
            gcs_path = f"{direc}/{os.path.basename(ceiling_path)}"
            self.fetch(
                source=gcs_path,
                force_download=self.overwrite,
            )

        assert self._check_files_exists(assembly_path, metadata_path,
                                        ceiling_path)

        # Use h5netcdf engine instead of netcdf4 to avoid HDF5/CUDA conflicts
        arr = xr.open_dataarray(assembly_path, engine='h5netcdf').load()
        metadata = pd.read_csv(metadata_path)
        assembly_repetition = self._preprocess_assembly(arr, metadata)
        assembly_repetition = assembly_repetition.sortby('image_id')
        if not self.repetition:
            self.data = average_repetition(assembly_repetition)
            self.stratification_labels = [
                coords[-1] for coords in self.data["multi_group"].values
            ]
        else:
            data = assembly_repetition.set_index(
                presentation=["image_id", "repetition"])
            data = data.unstack("presentation")
            self.data = data.transpose("image_id", "repetition", "neuroid")
            average_assembly = average_repetition(assembly_repetition)
            self.stratification_labels = [
                coords[-1] for coords in average_assembly["multi_group"].values
            ]
        self.ceiling = np.load(ceiling_path)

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


class FreemanZiemba2013AssemblyV1(FreemanZiemba2013Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), FreemanZiemba2013Assembly.__name__
        )
        super().__init__(root_dir=root, region='V1', **kwargs)


class FreemanZiemba2013AssemblyV2(FreemanZiemba2013Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), FreemanZiemba2013Assembly.__name__
        )
        super().__init__(root_dir=root, region='V2', **kwargs)


class FreemanZiemba2013AssemblyV1WithRepetition(FreemanZiemba2013Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), FreemanZiemba2013Assembly.__name__
        )
        super().__init__(root_dir=root, region='V1', repetition=True, **kwargs)


class FreemanZiemba2013AssemblyV2WithRepetition(FreemanZiemba2013Assembly):
    def __init__(self, **kwargs):
        root = os.path.join(
            get_data_home(), FreemanZiemba2013Assembly.__name__
        )
        super().__init__(root_dir=root, region='V2', repetition=True, **kwargs)
