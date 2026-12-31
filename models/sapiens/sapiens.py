"""Sapiens v1 (TorchScript) + Sapiens v2 (standalone backbone) wrapper.

Loading paths:
  * Sapiens v1: TorchScript checkpoints from HF
    `facebook/sapiens-pretrain-{0.3,0.6,1,2}b-torchscript`. Loaded with
    `torch.jit.load(path)` — no sapiens repo required.
  * Sapiens v2: safetensors checkpoints from HF
    `facebook/sapiens2-pretrain-{0.1,0.4,0.8,1,5}b`. Loaded by importing
    `sapiens.backbones.standalone.sapiens2.Sapiens2` from the
    facebookresearch/sapiens2 repo (installed via the wrapper's requirements.txt).

Both paths produce a torch.nn.Module / ScriptModule whose forward returns
backbone features.
"""

import os
import warnings
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from huggingface_hub import hf_hub_download


# ---------------------------------------------------------------------------- #
# Filename / arch tables.

# Sapiens v1 — TorchScript "lite" checkpoints (no python package needed).
_V1_CHECKPOINTS = {
    "SAPIENS-V1-0.3B": ("facebook/sapiens-pretrain-0.3b-torchscript",
                        "sapiens_0.3b_epoch_1600_torchscript.pt2"),
    "SAPIENS-V1-0.6B": ("facebook/sapiens-pretrain-0.6b-torchscript",
                        "sapiens_0.6b_epoch_1600_torchscript.pt2"),
    "SAPIENS-V1-1B":   ("facebook/sapiens-pretrain-1b-torchscript",
                        "sapiens_1b_epoch_173_torchscript.pt2"),
    "SAPIENS-V1-2B":   ("facebook/sapiens-pretrain-2b-torchscript",
                        "sapiens_2b_epoch_660_torchscript.pt2"),
}

# Sapiens v2 — safetensors via standalone backbone class.
# (arch tag, repo_id, filename, default img_size HxW, patch_size).
_V2_CHECKPOINTS = {
    "SAPIENS-V2-0.1B": ("sapiens2_0.1b", "facebook/sapiens2-pretrain-0.1b",
                        "sapiens2_0.1b_pretrain.safetensors", (1024, 768), 16),
    "SAPIENS-V2-0.4B": ("sapiens2_0.4b", "facebook/sapiens2-pretrain-0.4b",
                        "sapiens2_0.4b_pretrain.safetensors", (1024, 768), 16),
    "SAPIENS-V2-0.8B": ("sapiens2_0.8b", "facebook/sapiens2-pretrain-0.8b",
                        "sapiens2_0.8b_pretrain.safetensors", (1024, 768), 16),
    "SAPIENS-V2-1B":   ("sapiens2_1b",   "facebook/sapiens2-pretrain-1b",
                        "sapiens2_1b_pretrain.safetensors",   (1024, 768), 16),
    "SAPIENS-V2-5B":   ("sapiens2_5b",   "facebook/sapiens2-pretrain-5b",
                        "sapiens2_5b_pretrain.safetensors",   (1024, 768), 16),
}

# ImageNet RGB normalization used by sapiens.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------- #
class _ImagePreprocessor:
    """Lightweight, dependency-free image preprocessor matching sapiens norms."""

    def __init__(self, img_size_hw=(1024, 768)):
        self.h, self.w = img_size_hw
        self.mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)

    def __call__(self, image_or_list):
        if isinstance(image_or_list, list):
            imgs = []
            for x in image_or_list:
                imgs.append(self._to_tensor(x))
            return torch.cat(imgs, dim=0)
        return self._to_tensor(image_or_list)

    def _to_tensor(self, x) -> torch.Tensor:
        if isinstance(x, str) and os.path.isfile(x):
            img = Image.open(x).convert("RGB")
        elif isinstance(x, np.ndarray):
            img = Image.fromarray(np.uint8(x)).convert("RGB")
        elif isinstance(x, Image.Image):
            img = x.convert("RGB")
        else:
            raise ValueError(f"Unsupported input type {type(x)}")
        img = img.resize((self.w, self.h))  # PIL resize is (W, H)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        return (t - self.mean) / self.std


# ---------------------------------------------------------------------------- #
class Sapiens:
    """Unified loader for Sapiens v1 (TorchScript) and v2 (safetensors backbone)."""

    def __init__(self):
        self.model_mappings = {**_V1_CHECKPOINTS, **_V2_CHECKPOINTS}
        self.processor = None
        self.input_size_hw = (1024, 768)
        self.static = True

    # ----- preprocess ------------------------------------------------------- #
    def preprocess_fn(self, input_data, fps=None):
        if self.processor is None:
            raise ValueError(
                "Processor not initialized. Call get_model() first.")

        if isinstance(input_data, list):
            if os.environ.get("BBS_IMAGE_FPS_PER_TR") == "1" and len(input_data) > 1:
                input_data = [input_data[len(input_data) // 2]]
            return self.processor(input_data)
        return self.processor(input_data)

    # ----- model loaders ---------------------------------------------------- #
    def _load_v1(self, identifier: str) -> nn.Module:
        repo_id, filename = _V1_CHECKPOINTS[identifier]
        ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename)
        # Sapiens v1 was traced at 1024x1024.
        self.input_size_hw = (1024, 1024)
        self.processor = _ImagePreprocessor(self.input_size_hw)
        model = torch.jit.load(ckpt_path, map_location="cpu").eval()
        return model

    def _load_v2(self, identifier: str) -> nn.Module:
        try:
            from sapiens.backbones.standalone.sapiens2 import Sapiens2
        except ImportError as e:
            raise ImportError(
                "Sapiens v2 requires the sapiens package. Install via:\n"
                "  pip install -r models/sapiens/requirements.txt"
            ) from e
        from safetensors.torch import load_file

        arch, repo_id, filename, img_size_hw, patch_size = _V2_CHECKPOINTS[identifier]
        ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename)
        self.input_size_hw = img_size_hw
        self.processor = _ImagePreprocessor(img_size_hw)
        model = Sapiens2(arch=arch, img_size=img_size_hw,
                         patch_size=patch_size).eval()
        state = load_file(ckpt_path)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            warnings.warn(
                f"[Sapiens2] {len(missing)} missing / {len(unexpected)} unexpected "
                f"keys (first few missing: {missing[:3]}; unexpected: {unexpected[:3]})"
            )
        return model

    def get_model(self, identifier: str) -> nn.Module:
        if identifier in _V1_CHECKPOINTS:
            return self._load_v1(identifier)
        if identifier in _V2_CHECKPOINTS:
            return self._load_v2(identifier)
        raise ValueError(
            f"Unknown identifier: {identifier}. "
            f"Available: {', '.join(self.model_mappings.keys())}"
        )

    # ----- post-process ----------------------------------------------------- #
    def postprocess_fn(self, features_np):
        # v1 TorchScript returns (B, embed_dim, H, W) feature maps.
        # v2 returns (B, num_tokens, embed_dim) per the model card example.
        if features_np.ndim == 4:
            B, C, H, W = features_np.shape
            # (B, T, C)
            return features_np.reshape(B, C, H * W).transpose(0, 2, 1)
        if features_np.ndim == 3:
            return features_np  # already (B, T, C)
        return features_np.reshape(features_np.shape[0], -1)
