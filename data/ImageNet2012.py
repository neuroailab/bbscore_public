import os
from typing import Optional, Callable
from sklearn.datasets import get_data_home
import torch
from torchvision.datasets import ImageNet as TorchVisionImageNet
from torchvision import transforms
from PIL import Image
import numpy as np

from data.base import BaseDataset
from data.augmentations import rand_augment_transform, _FILL, randaugment_parallel, randaugment_threaded


class ImageNetDataset(BaseDataset, torch.utils.data.Dataset):
    URLS = {
        'train':  'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar',
        'val':    'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar',
        'devkit': 'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz',
    }

    def __init__(
        self,
        root_dir: Optional[str] = None,
        split: str = 'train',
        preprocess: Optional[Callable] = None,
        apply_randaugment: bool = False,
        randaugment_config_str: str = 'rand-m9-n2-mstd0.5',
        overwrite: bool = False,
    ):
        super().__init__(root_dir)
        assert split in ('train', 'val'), "split must be 'train' or 'val'"

        self.split = split
        self.overwrite = overwrite
        self.preprocess = preprocess
        self.apply_randaugment = apply_randaugment
        self.randaugment_transform = None

        if self.apply_randaugment and self.split == 'train':
            hparams = {"img_mean": _FILL,
                       "translate_const": 100, "magnitude_std": 0.5}
            self.randaugment_transform = rand_augment_transform(
                randaugment_config_str, hparams)

        # Download logic (same as before)
        to_download = ['train', 'devkit'] if split == 'train' else [
            'val', 'devkit']
        for key in to_download:
            url = self.URLS[key]
            fname = os.path.basename(url)
            dst = os.path.join(self.root_dir, fname)
            extracted_dir = os.path.join(
                self.root_dir, key) if key in ('train', 'val') else None
            if overwrite or (not os.path.isfile(dst) and (extracted_dir is None or not os.path.isdir(extracted_dir))):
                self.fetch(source=url, filename=fname,
                           method='http', force_download=overwrite)

        if self.preprocess is None:
            self.preprocess = self._default_transform()

        # Use torchvision ImageNet to get samples (paths and labels)
        # We will load and transform images ourselves in __getitem__
        self._torchvision_dataset = TorchVisionImageNet(
            root=self.root_dir,
            split=self.split,
            transform=None,  # if apply_randaugment else self.preprocess # We apply transforms manually
        )
        print(
            f"ImageNetDataset '{split}' initialized. RandAugment: {self.apply_randaugment and self.split == 'train'}. Samples: {len(self._torchvision_dataset)}")

    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                                 0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self._torchvision_dataset)

    def __getitem__(self, idx: int):
        img_path, target_label = self._torchvision_dataset.samples[idx]
        raw_img = [Image.open(img_path).convert("RGB")]
        if self.randaugment_transform and self.split == 'train':
            raw_img = self.randaugment_transform(raw_img)
            raw_img = randaugment_threaded(
                raw_img, self.randaugment_transform, num_workers=8)
        # Apply the feature extractor's preprocessing
        preprocessed_img_tensor = self.preprocess(raw_img)
        return preprocessed_img_tensor, target_label

    @property
    def classes(self):
        return self._torchvision_dataset.classes

    @property
    def class_to_idx(self):
        return self._torchvision_dataset.class_to_idx


class ImageNetTrain(ImageNetDataset):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), ImageNetDataset.__name__)
        super().__init__(
            root_dir=root,
            overwrite=overwrite,
            preprocess=preprocess,
            apply_randaugment=False,
            split='train'
        )


class ImageNetValidation(ImageNetDataset):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None
    ):
        root = os.path.join(get_data_home(), ImageNetDataset.__name__)
        super().__init__(
            root_dir=root,
            overwrite=overwrite,
            preprocess=preprocess,
            apply_randaugment=False,  # RandAugment off for val
            split='val'
        )


class AugmentedImageNetTrain(ImageNetDataset):
    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        root = os.path.join(get_data_home(), ImageNetDataset.__name__)
        super().__init__(
            root_dir=root,
            overwrite=overwrite,
            preprocess=preprocess,
            apply_randaugment=True,
            randaugment_config_str='rand-m9-n2-mstd0.5',
            split='train',
        )
