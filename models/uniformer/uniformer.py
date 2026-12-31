from .uniformer_model import UNIFORMER_MODEL
import os
import copy
import numpy as np

from PIL import Image
from sklearn.datasets import get_data_home

import mmengine
import mmaction
from mmaction.apis import inference_recognizer, init_recognizer
from mmengine import Config
from mmengine.dataset import Compose, pseudo_collate

from mmaction.datasets.transforms import FormatShape, PackActionInputs
from mmengine.registry import TRANSFORMS
import torch
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class UniFormerV2:
    """Loads pre-trained MAE self-supervised vision models."""

    def __init__(self):
        """Initializes the MAE loader."""
        self.model_mappings = {
            "UniFormer-V2-B": {"config": "models/uniformer/helpers/uniformerv2-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics400-rgb.py",
                               "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/recognition/uniformerv2/uniformerv2-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics400-rgb/uniformerv2-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics400-rgb_20230313-75be0806.pth"
                               },
            "UniFormer-V2-L": {"config": "models/uniformer/helpers/uniformerv2-large-p14-res224_clip-kinetics710-pre_u32_kinetics400-rgb.py",
                               "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/recognition/uniformerv2/kinetics400/uniformerv2-large-p14-res224_clip-kinetics710-pre_u32_kinetics400-rgb_20221219-56a46f64.pth"
                               }
        }
        # MAE normalization values
        self.static = False
        self.fps = 25
        self.processor = None

    def preprocess_fn(self, input_data, fps=None):
        """
        Preprocesses input data for Uniformer.

        Args:
            input_data: PIL Image, file path (str), or numpy array.

        Returns:
            torch.Tensor: Preprocessed input tensor.
        """
        frames = []

        # Handle different input types
        if isinstance(input_data, list) or isinstance(input_data, Image.Image):
            if isinstance(input_data, Image.Image):
                input_data = [np.uint8(input_data)]

            for frame in input_data:
                if isinstance(frame, np.ndarray):
                    frame = np.uint8(frame)
                frames.append(frame)

        else:
            raise ValueError(
                "Input must be a video file path, list of frames, or tensor"
            )

        if fps is not None:
            target_fps = getattr(self, "fps", None)
            if target_fps is not None and target_fps != fps and len(frames) > 1:
                orig_count = len(frames)
                duration_sec = orig_count / float(fps)
                new_count = int(round(duration_sec * float(target_fps)))
                # pick evenly spaced frames
                indices = np.linspace(
                    0, orig_count - 1, num=new_count).astype(int)
                frames = [frames[i] for i in indices]

        # Determine required frame count
        num_frames = len(frames)
        full_num_frames = self._full_num_frames

        # Optimization: for single static images, only process 1 frame.
        # With no_lmhra=True, resblocks do purely spatial attention (no temporal
        # mixing), so each frame is processed independently. For identical frames
        # the hook output at resblocks.N is identical per frame.
        # T is set dynamically in UNIFORMER_MODEL.forward() based on input shape.
        if num_frames == 1:
            required_num_frames = 1
        else:
            required_num_frames = full_num_frames
            if num_frames < required_num_frames:
                last_frame = frames[-1] if frames else Image.new(
                    "RGB", (256, 256))
                frames += [last_frame] * (required_num_frames - num_frames)
            elif num_frames > required_num_frames:
                indices = np.linspace(
                    0, num_frames - 1, required_num_frames, dtype=int)
                frames = [frames[i] for i in indices]

        # 1) Make a copy of the original list‐of‐dicts
        proc_copy = copy.deepcopy(self.processor)

        # 2) Mutate the copy
        for i, pipeline in enumerate(proc_copy):
            if pipeline["type"] in ["ThreeCrop", "TenCrop"]:
                proc_copy[i] = {
                    "type": "CenterCrop",
                    "crop_size": pipeline["crop_size"],
                }
            if pipeline["type"] == "SampleFrames":
                proc_copy[i].update({"num_clips": 1, "frame_interval": 1})
            if pipeline["type"] == "Resize":
                # Suppose `frames` is already in scope
                h, w = np.uint8(frames[0]).shape[:2]
                aspect_ratio = w / h
                if h < w:
                    new_h = 256
                    new_w = int(w * 256 / h)
                else:
                    new_w = 256
                    new_h = int(h * 256 / w)

                proc_copy[i] = {
                    "type": "Resize",
                    "scale": (new_w, new_h),   # (width, height)
                    "keep_ratio": False        # force exactly (new_h × new_w)
                }

                proc_copy.insert(i + 1, {
                    "type": "CenterCrop",
                    "crop_size": (new_w, 256)
                })

        processor = Compose(proc_copy[3:])

        frames = np.stack(frames)
        data = {'imgs': frames, 'num_clips': 1,
                'modality': 'RGB', 'clip_len': required_num_frames}
        data = processor(data)

        return data

    def get_model(self, identifier):
        """
        Loads a MAE model based on the identifier.

        Args:
            identifier (str): Identifier for the MAE variant.

        Returns:
            model: The loaded MAE model.

        Raises:
            ValueError: If the identifier is unknown.
        """
        self.identifier = identifier
        self._full_num_frames = 32 if "-L" in identifier else 8

        for prefix, model_url in self.model_mappings.items():
            if identifier == prefix:
                # Define weights directory and ensure it exists.
                weights_dir = os.path.join(
                    get_data_home(), 'weights', self.__class__.__name__)
                os.makedirs(weights_dir, exist_ok=True)

                # Determine local file name from the URL.
                config_path = model_url['config']
                checkpoint = model_url['checkpoint']
                config = mmengine.Config.fromfile(config_path)

                test_pipeline_cfg = config.test_pipeline
                # SampleFrames: clip_len x frame_interval (sampling interval) x num_clips
                # change every ThreeCrop and TenCrop to CenterCrop
                self.processor = test_pipeline_cfg

                self._raw_model = UNIFORMER_MODEL(
                    config, checkpoint, device="cuda")
                print('Loaded')
                # No torch.compile: T changes dynamically per batch (1 for
                # static images, 32 for video) which causes recompilation.
                # The 32x frame reduction already provides the main speedup.
                self.model = self._raw_model.half()
                return self.model

        raise ValueError(
            f"Unknown model identifier: {identifier}. Available prefixes: {', '.join(self.model_mappings.keys())}"
        )

    def postprocess_fn(self, features_np):
        """Postprocesses UniFormer hook output by flattening spatial+hidden dims.

        Args:
            features_np (np.ndarray): Hook output shape (spatial, 1, B*T, hidden)
                e.g. (257, 1, B*T, 1024).

        Returns:
            np.ndarray: Flattened features of shape (B, T, spatial*hidden).
                T = actual number of input frames (1 for static images).
        """
        # _actual_T is set in UNIFORMER_MODEL.forward() in the main process.
        actual_t = self._raw_model._actual_T

        if isinstance(features_np, torch.Tensor):
            features_np = features_np.detach().cpu().numpy()

        # Transpose so spatial and hidden dims are contiguous per (batch, time) slice.
        features_np = features_np.transpose(
            1, 2, 0, 3)  # (1, B*T, spatial, hidden)

        batch_size = features_np.shape[1] // actual_t
        flattened_features = features_np.reshape(batch_size, actual_t, -1)

        return flattened_features
