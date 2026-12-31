import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as F

from vonenet import VOneNet

# VOneNet-specific normalization
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)


class GaborFilter:
    """Standalone Gabor filter bank using vonenet's VOneBlock.

    Extracts V1-like simple and complex cell responses from images
    using biologically-motivated Gabor filters (DeValois 1982, Ringach 2002).
    No pretrained weights needed — filters are generated procedurally.
    """

    def __init__(self):
        self.static = True
        self.model_mappings = {
            "gabor_filter": {
                "noise_mode": None,
            },
            "gabor_filter_small": {
                "noise_mode": None,
                "simple_channels": 128,
                "complex_channels": 128,
            },
            "gabor_filter_tiny": {
                "noise_mode": None,
                "simple_channels": 64,
                "complex_channels": 64,
            },
            "gabor_filter_stochastic": {
                "noise_mode": "neuronal",
                "noise_scale": 0.35,
                "noise_level": 0.07,
            },
        }

    def preprocess_fn(self, input_data, fps=None):
        """Preprocesses input for the Gabor filter model.

        Args:
            input_data: PIL.Image or list of PIL.Image.
            fps: Unused.

        Returns:
            torch.Tensor of shape [B, 3, 224, 224], normalized.
        """
        if isinstance(input_data, Image.Image):
            frames_pil = [input_data.convert("RGB")]
        elif isinstance(input_data, list):
            frames_pil = []
            for img in input_data:
                if not isinstance(img, Image.Image):
                    raise ValueError("All elements must be PIL.Image")
                frames_pil.append(img.convert("RGB"))
        else:
            raise ValueError(
                "Input must be a PIL.Image or a list of PIL.Image.")

        np_frames = np.stack(
            [np.array(img, dtype=np.uint8) for img in frames_pil], axis=0
        )

        arr = torch.from_numpy(np_frames)
        arr = arr.permute(0, 3, 1, 2).float().div(255.0)

        arr = F.resize(
            arr, size=256, interpolation=Image.BILINEAR, antialias=True)
        arr = F.center_crop(arr, output_size=(224, 224))
        arr = F.normalize(arr, NORMALIZE_MEAN, NORMALIZE_STD)

        return arr

    def get_model(self, identifier):
        """Creates the Gabor filter model (VOneBlock without CNN backend).

        Args:
            identifier (str): Model variant identifier.

        Returns:
            The VOneBlock model.
        """
        if identifier not in self.model_mappings:
            raise ValueError(
                f"Unknown identifier: {identifier}. "
                f"Available: {list(self.model_mappings.keys())}"
            )

        config = self.model_mappings[identifier]
        noise_mode = config.get("noise_mode", None)
        noise_scale = config.get("noise_scale", 1)
        noise_level = config.get("noise_level", 1)

        simple_channels = config.get("simple_channels", 256)
        complex_channels = config.get("complex_channels", 256)

        model = VOneNet(
            model_arch=None,
            simple_channels=simple_channels,
            complex_channels=complex_channels,
            noise_mode=noise_mode,
            noise_scale=noise_scale,
            noise_level=noise_level,
            k_exc=25,
            ksize=25,
            stride=4,
            image_size=224,
            visual_degrees=8,
        )

        model.eval()
        self.model = model
        return self.model

    def postprocess_fn(self, features):
        """Flattens features to (batch_size, T, -1)."""
        B, T = features.shape[0], features.shape[1]
        return features.reshape(B, T, -1)
