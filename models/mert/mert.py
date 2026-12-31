"""MERT wrapper — closest HF-loadable substitute for AudioMAE.

Meta's official AudioMAE checkpoints are only distributed via Google Drive
and the repo is not pip-installable, so an out-of-the-box AudioMAE wrapper
isn't reproducible from a single requirements.txt install. MERT (Music
Encoder Representations from Transformers) is the closest publicly hosted
audio SSL model: HuBERT-style encoder, masked-prediction objective, trained
on raw audio. It plays the same "audio SSL with masking" role for the
cross-region voxel analyses, fully reproducible from `pip install`.

If the team later wants the *exact* Meta AudioMAE, the recommended path is
to vendor models_mae.py from facebookresearch/AudioMAE and load the
Google-Drive checkpoint manually — that wrapper can live alongside this one.
"""

import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor


class MERT:
    """Pre-trained MERT audio encoders (HuBERT-style SSL on music)."""

    def __init__(self):
        self.model_mappings = {
            "MERT-V1-95M": "m-a-p/MERT-v1-95M",
            "MERT-V1-330M": "m-a-p/MERT-v1-330M",
        }
        self.processor = None
        self.static = True
        self.modality = "audio"

    def preprocess_fn(self, input_data):
        if self.processor is None:
            raise ValueError(
                "Processor not initialized. Call get_model() first.")
        if isinstance(input_data, torch.Tensor):
            input_data = input_data.numpy()
        # MERT expects 24 kHz audio. Caller is responsible for resampling.
        inputs = self.processor(
            input_data, sampling_rate=24000,
            return_tensors="pt", padding=True,
        )
        return inputs.input_values.squeeze(0)

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(f"Unknown identifier: {identifier}")
        name = self.model_mappings[identifier]
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            name, trust_remote_code=True)
        model = AutoModel.from_pretrained(name, trust_remote_code=True)
        return model

    def postprocess_fn(self, features):
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
        if features.ndim == 3:
            return features.mean(axis=1)
        return features.reshape(features.shape[0], -1)
