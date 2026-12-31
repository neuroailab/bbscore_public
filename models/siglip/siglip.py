"""SigLIP / SigLIP-2 vision-encoder wrapper.

Loads the vision tower of either SigLIP (sigmoid-loss CLIP variant) or
SigLIP-2 (improved version with better captioning + locality features).
Shares the same image-input convention as the existing CLIP wrapper.
"""

import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class SigLIP:
    """Loads pre-trained SigLIP / SigLIP-2 vision encoders (vision tower only)."""

    def __init__(self):
        self.model_mappings = {
            "SIGLIP-BASE-224": ("google/siglip-base-patch16-224", 224),
            "SIGLIP-LARGE-256": ("google/siglip-large-patch16-256", 256),
            "SIGLIP-SO400M-384": ("google/siglip-so400m-patch14-384", 384),
            "SIGLIP2-BASE-224": ("google/siglip2-base-patch16-224", 224),
            "SIGLIP2-LARGE-256": ("google/siglip2-large-patch16-256", 256),
            "SIGLIP2-SO400M-384": ("google/siglip2-so400m-patch14-384", 384),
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

        return self.processor(images=img, return_tensors="pt").pixel_values.half()

    def get_model(self, identifier):
        for prefix, (model_name, size) in self.model_mappings.items():
            if identifier.startswith(prefix):
                self.input_size = size
                full_model = AutoModel.from_pretrained(
                    model_name, torch_dtype=torch.float16)
                # Strip the text tower; keep only the vision encoder.
                model = full_model.vision_model
                # Use the image-only processor to avoid the SentencePiece
                # dependency that the full SigLIP/SigLIP-2 text tokenizer pulls in.
                self.processor = AutoImageProcessor.from_pretrained(
                    model_name, use_fast=True)
                try:
                    model = torch.compile(model)
                except Exception as e:
                    print(f"[SigLIP] torch.compile failed: {e}")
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
