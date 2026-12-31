"""OpenCLIP / DFN-CLIP / MetaCLIP vision-encoder wrapper.

Uses the `open_clip` library so we can pull arbitrary CLIP-family checkpoints
(LAION's open_clip releases, Apple's DFN-CLIP, Meta's MetaCLIP, etc.) by their
HuggingFace hub id. Only the vision tower is returned.
"""

import os

import numpy as np
import open_clip
import torch
from PIL import Image

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class OpenCLIP:
    """Pre-trained CLIP-family vision encoders served via open_clip."""

    def __init__(self):
        # value = (open_clip model name, pretrained tag or None for hf-hub)
        self.model_mappings = {
            "OPENCLIP-LAION-VIT-L-14":
                ("ViT-L-14", "laion2b_s32b_b82k"),
            "OPENCLIP-LAION-VIT-H-14":
                ("ViT-H-14", "laion2b_s32b_b79k"),
            "OPENCLIP-LAION-VIT-G-14":
                ("ViT-g-14", "laion2b_s12b_b42k"),
            "OPENCLIP-DFN-VIT-L-14":
                ("hf-hub:apple/DFN2B-CLIP-ViT-L-14", None),
            "OPENCLIP-DFN-VIT-H-14":
                ("hf-hub:apple/DFN5B-CLIP-ViT-H-14", None),
            "OPENCLIP-METACLIP-VIT-L-14":
                ("hf-hub:facebook/metaclip-l14-fullcc2.5b", None),
            "OPENCLIP-METACLIP-VIT-H-14":
                ("hf-hub:facebook/metaclip-h14-fullcc2.5b", None),
        }
        self.processor = None
        self.input_size = 224
        self.static = True

    def preprocess_fn(self, input_data, fps=None):
        if self.processor is None:
            raise ValueError(
                "Processor not initialized. Call get_model() first.")

        if isinstance(input_data, str) and os.path.isfile(input_data):
            img = Image.open(input_data).convert("RGB")
        elif isinstance(input_data, np.ndarray):
            img = Image.fromarray(np.uint8(input_data)).convert("RGB")
        elif isinstance(input_data, Image.Image):
            img = input_data.convert("RGB")
        elif isinstance(input_data, list):
            if (os.environ.get("BBS_IMAGE_FPS_PER_TR") == "1"
                    and len(input_data) > 1):
                input_data = [input_data[len(input_data) // 2]]
            tensors = [self.processor(i.convert("RGB")) for i in input_data]
            return torch.stack(tensors, dim=0)
        else:
            raise ValueError(
                "Input must be PIL, file path, list of PIL, or numpy array")

        return self.processor(img).unsqueeze(0)

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(
                f"Unknown identifier: {identifier}. "
                f"Available: {', '.join(self.model_mappings.keys())}")
        model_name, pretrained = self.model_mappings[identifier]
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        # Vision tower only.
        visual = model.visual
        self.processor = preprocess
        if hasattr(visual, "image_size"):
            sz = visual.image_size
            self.input_size = sz[0] if isinstance(sz, (tuple, list)) else sz
        return visual

    def postprocess_fn(self, features_np):
        batch_size = features_np.shape[0]
        if features_np.ndim >= 3:
            T = features_np.shape[1]
            return features_np.reshape(batch_size, T, -1)
        return features_np.reshape(batch_size, -1)
