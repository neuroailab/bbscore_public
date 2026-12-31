"""Audio Spectrogram Transformer (AST) wrapper.

A 4th audio-family member alongside Whisper / Wav2Vec2 / HuBERT — and a
*different* objective: ViT trained on audio spectrograms with AudioSet
classification supervision (no STT, no contrastive). Useful for testing
whether the auditory-cortex uplift in Whisper is specific to speech-trained
models or generic to audio-trained models.
"""

import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTModel


class AST:
    """Pre-trained Audio Spectrogram Transformer encoders (AudioSet)."""

    def __init__(self):
        self.model_mappings = {
            "AST-AUDIOSET-10-10": "MIT/ast-finetuned-audioset-10-10-0.4593",
            "AST-AUDIOSET-10-10-0448": "MIT/ast-finetuned-audioset-10-10-0.448",
            "AST-AUDIOSET-12-12": "MIT/ast-finetuned-audioset-12-12-0.447",
            "AST-AUDIOSET-14-14": "MIT/ast-finetuned-audioset-14-14-0.443",
            "AST-AUDIOSET-16-16": "MIT/ast-finetuned-audioset-16-16-0.442",
            "AST-SPEECH-COMMANDS": "MIT/ast-finetuned-speech-commands-v2",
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
        wav = np.asarray(input_data, dtype=np.float32).reshape(-1)
        # ta_kaldi.fbank needs at least one 25 ms window (400 samples
        # @ 16 kHz). Boundary TRs can yield near-empty clips (e.g. 221
        # samples), which assert in the feature extractor; zero-pad them.
        # The processor still pads/truncates the spectrogram to max_length
        # frames, so the output stays (1024, 128).
        min_samples = 400
        if wav.shape[0] < min_samples:
            wav = np.pad(wav, (0, min_samples - wav.shape[0]))
        # AST defaults to 16 kHz mel-spectrogram features. Returns
        # input_values of shape (batch, max_length, num_mel_bins).
        inputs = self.processor(
            wav, sampling_rate=16000,
            return_tensors="pt", padding=True,
        )
        # preprocess_fn is called per sample, so drop the processor's
        # batch-of-1 dim: (1, 1024, 128) -> (1024, 128). The DataLoader
        # collate then restores the real batch and AST.forward sees
        # (B, 1024, 128) as required. Matches whisper/wav2vec2/mert; keeping
        # the dim yielded (B, 1, 1024, 128) -> 5-D conv2d crash.
        return inputs.input_values.squeeze(0)

    def get_model(self, identifier):
        for prefix, model_name in self.model_mappings.items():
            if identifier.startswith(prefix):
                self.processor = ASTFeatureExtractor.from_pretrained(
                    model_name)
                model = ASTModel.from_pretrained(model_name)
                try:
                    model = torch.compile(model)
                except Exception as e:
                    print(f"[AST] torch.compile failed: {e}")
                return model
        raise ValueError(
            f"Unknown identifier: {identifier}. "
            f"Available prefixes: {', '.join(self.model_mappings.keys())}")

    def postprocess_fn(self, features):
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
        if features.ndim == 3:
            return features.mean(axis=1)
        return features.reshape(features.shape[0], -1)
