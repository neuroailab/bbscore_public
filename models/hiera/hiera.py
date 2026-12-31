"""Hiera image-encoder wrapper (Meta's hierarchical ViT, MAE-pretrained)."""

import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, HieraModel

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class Hiera:
    """Pre-trained Hiera image encoder (224x224 ImageNet-MAE / IN-1k)."""

    def __init__(self):
        self.model_mappings = {
            "HIERA-TINY-224": "facebook/hiera-tiny-224-hf",
            "HIERA-SMALL-224": "facebook/hiera-small-224-hf",
            "HIERA-BASE-224": "facebook/hiera-base-224-hf",
            "HIERA-BASE-PLUS-224": "facebook/hiera-base-plus-224-hf",
            "HIERA-LARGE-224": "facebook/hiera-large-224-hf",
            "HIERA-HUGE-224": "facebook/hiera-huge-224-hf",
        }
        self.processor = None
        self.input_size = 224
        self.static = True

    def preprocess_fn(self, input_data, fps=None):
        if self.processor is None:
            raise ValueError(
                "Processor not initialized. Call get_model() first.")

        size = (self.input_size, self.input_size)
        if isinstance(input_data, str) and os.path.isfile(input_data):
            img = Image.open(input_data).convert("RGB").resize(size)
        elif isinstance(input_data, np.ndarray):
            img = Image.fromarray(np.uint8(input_data)
                                  ).convert("RGB").resize(size)
        elif isinstance(input_data, Image.Image):
            img = input_data.convert("RGB").resize(size)
        elif isinstance(input_data, list):
            if os.environ.get("BBS_IMAGE_FPS_PER_TR") == "1" and len(input_data) > 1:
                input_data = [input_data[len(input_data) // 2]]
            img = [i.convert("RGB").resize(size) for i in input_data]
        else:
            raise ValueError(
                "Input must be a PIL Image, file path, list of PIL Images, or numpy array")

        return self.processor(images=img, return_tensors="pt").pixel_values

    def get_model(self, identifier):
        for prefix, model_name in self.model_mappings.items():
            if identifier.startswith(prefix):
                model = HieraModel.from_pretrained(model_name)
                self.processor = AutoImageProcessor.from_pretrained(
                    model_name, use_fast=True)
                try:
                    model = torch.compile(model)
                except Exception as e:
                    print(f"[Hiera] torch.compile failed: {e}")
                return model
        raise ValueError(
            f"Unknown identifier: {identifier}. "
            f"Available prefixes: {', '.join(self.model_mappings.keys())}")

    def postprocess_fn(self, features_np):
        batch_size = features_np.shape[0]
        if features_np.ndim >= 3:
            T = features_np.shape[1]
            return features_np.reshape(batch_size, T, -1)
        return features_np.reshape(batch_size, -1)
