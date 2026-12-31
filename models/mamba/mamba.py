"""Mamba (state-space) text wrapper.

Note on vision Mamba: VMamba and Vim ship only research-format checkpoints
with no HF transformers integration. We add the text-only Mamba family from
state-spaces here; vision Mamba will need a separate wrapper that pulls the
hustvl/Vim or MzeroMiko/VMamba repos. For voxel benchmarks with audio /
text-transcript inputs, the text Mamba models are immediately usable.
"""

import numpy as np
import torch
from transformers import AutoTokenizer, MambaModel


class Mamba:
    """Pre-trained Mamba (state-space) text encoders."""

    def __init__(self):
        self.model_mappings = {
            "MAMBA-130M": "state-spaces/mamba-130m-hf",
            "MAMBA-370M": "state-spaces/mamba-370m-hf",
            "MAMBA-790M": "state-spaces/mamba-790m-hf",
            "MAMBA-1.4B": "state-spaces/mamba-1.4b-hf",
            "MAMBA-2.8B": "state-spaces/mamba-2.8b-hf",
        }
        self.tokenizer = None
        self.static = True
        self.modality = "text"

    def preprocess_fn(self, input_data):
        if self.tokenizer is None:
            raise ValueError(
                "Tokenizer not initialized. Call get_model() first.")
        # The voxel-text benchmark may hand us a single string OR a list
        # of per-TR strings for one chunk. Concatenate the list so a
        # __getitem__ call always returns one tokenized sample of fixed
        # shape [seq_len] — the DataLoader collate (torch.stack) then
        # produces [B, seq_len] cleanly.
        if isinstance(input_data, str):
            text = input_data
        elif isinstance(input_data, list) and all(isinstance(x, str)
                                                  for x in input_data):
            text = " ".join(input_data)
        else:
            raise ValueError("Mamba expects str or list[str] input")
        out = self.tokenizer(text, return_tensors="pt",
                             padding="max_length",
                             truncation=True, max_length=512)
        return out.input_ids.squeeze(0)

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(f"Unknown identifier: {identifier}")
        name = self.model_mappings[identifier]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = MambaModel.from_pretrained(name)
        return model

    def postprocess_fn(self, features):
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
        if features.ndim == 3:
            return features.mean(axis=1)  # mean-pool tokens
        return features.reshape(features.shape[0], -1)
