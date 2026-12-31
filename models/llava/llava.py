"""LLaVA wrapper — multimodal vision-language LLM.

Returns the *projected* vision features (vision tower → multi-modal projector),
which are the LLM-aligned visual representation. This is novel beyond a plain
CLIP encoder: it's "what the LLM sees" after fusing the visual signal into the
language model's embedding space.
"""

import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration


def _resolve_attr(root, paths):
    """Walk possible dotted attribute paths to locate a sub-module."""
    for path in paths:
        obj = root
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError(
        f"None of {paths!r} resolved on {type(root).__name__}.")


class _LlavaProjectedVision(nn.Module):
    """Vision tower + multi-modal projector, exposed as a single nn.Module."""

    def __init__(self, full):
        super().__init__()
        # transformers 4.x: full.vision_tower / full.multi_modal_projector
        # transformers 5.x: full.model.vision_tower / full.model.multi_modal_projector
        self.vision_tower = _resolve_attr(
            full, ["vision_tower", "model.vision_tower"])
        self.projector = _resolve_attr(
            full, ["multi_modal_projector", "model.multi_modal_projector"])

    def forward(self, x):
        v = self.vision_tower(x)
        feats = (v.last_hidden_state if hasattr(v, "last_hidden_state") else v)
        return self.projector(feats)


class LlaVA:
    """LLaVA-1.5 / LLaVA-Next vision-projected representation."""

    def __init__(self):
        self.model_mappings = {
            "LLAVA-1.5-7B": "llava-hf/llava-1.5-7b-hf",
            "LLAVA-1.5-13B": "llava-hf/llava-1.5-13b-hf",
            "LLAVA-NEXT-MISTRAL-7B": "llava-hf/llava-v1.6-mistral-7b-hf",
            "LLAVA-NEXT-VICUNA-7B": "llava-hf/llava-v1.6-vicuna-7b-hf",
        }
        self.processor = None
        self.input_size = 336  # LLaVA's vision tower is CLIP-L-14-336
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
            if (os.environ.get("BBS_IMAGE_FPS_PER_TR") == "1"
                    and len(input_data) > 1):
                input_data = [input_data[len(input_data) // 2]]
            img = [i.convert("RGB").resize(size) for i in input_data]
        else:
            raise ValueError(
                "Input must be PIL, file path, list of PIL, or numpy array")

        # Use the image processor only — text tokenizer not needed here.
        proc = self.processor.image_processor
        return proc(images=img, return_tensors="pt").pixel_values.half()

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(f"Unknown identifier: {identifier}")
        name = self.model_mappings[identifier]
        full = LlavaForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.float16,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(name)
        return _LlavaProjectedVision(full)

    def postprocess_fn(self, features_np):
        batch_size = features_np.shape[0]
        if features_np.ndim >= 3:
            T = features_np.shape[1]
            return features_np.reshape(batch_size, T, -1)
        return features_np.reshape(batch_size, -1)
