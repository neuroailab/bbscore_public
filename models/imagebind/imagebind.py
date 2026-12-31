"""ImageBind wrapper (Meta's multimodal alignment model).

Exposes the vision branch by default; the underlying model also has audio,
text, depth, IMU, and thermal towers reachable via wrapper.full_model.
"""

import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class _BatchFirstBlock(nn.Module):
    """Wraps an ImageBind transformer block so its forward returns batch-first.

    ImageBind's trunks (`SimpleTransformer`) transpose batch-first input to
    seq-first via `pre_transformer_layer` (an EinOpsRearrange), run the
    blocks in seq-first, then transpose back via `post_transformer_layer`.
    Inside each block, `nn.MultiheadAttention` is configured with
    `batch_first=False`. BBScore's FeatureExtractor expects hook outputs
    with shape `(N, ..., D)`, so block outputs `(L, N, D)` trip the
    shape-restoration check before postprocess_fn can intervene.

    Wrapping every block makes the wrapper-module return value batch-first.
    Subsequent blocks then receive batch-first input, which the wrapper
    transposes back to seq-first before calling the inner block. The first
    block is special: its input arrives seq-first directly from
    `pre_transformer_layer`, so no input transpose is applied.
    """

    def __init__(self, block, is_first):
        super().__init__()
        self.block = block
        self._is_first = is_first

    def forward(self, x, *args, **kwargs):
        if not self._is_first and isinstance(x, torch.Tensor) and x.ndim == 3:
            x = x.transpose(0, 1).contiguous()
        out = self.block(x, *args, **kwargs)
        if isinstance(out, torch.Tensor) and out.ndim == 3:
            return out.transpose(0, 1).contiguous()
        return out


class _ImageBindVision(nn.Module):
    """Thin wrapper turning ImageBind's dict-in/dict-out API into tensor-in."""

    def __init__(self, full_model):
        super().__init__()
        self.full = full_model

    def forward(self, x):
        from imagebind.models.imagebind_model import ModalityType
        out = self.full({ModalityType.VISION: x})
        return out[ModalityType.VISION]


class ImageBind:
    """Pre-trained ImageBind multimodal encoders. Vision branch only by default."""

    def __init__(self):
        self.model_mappings = {"IMAGEBIND-HUGE": "imagebind_huge"}
        self.processor = None
        self.input_size = 224
        self.static = True

    def preprocess_fn(self, input_data, fps=None):
        if isinstance(input_data, list):
            if (os.environ.get("BBS_IMAGE_FPS_PER_TR") == "1"
                    and len(input_data) > 1):
                input_data = [input_data[len(input_data) // 2]]
        else:
            input_data = [input_data]

        # Save to temp paths and use ImageBind's loader (matches its training norms).
        from imagebind.data import load_and_transform_vision_data
        paths = []
        try:
            for x in input_data:
                if isinstance(x, str) and os.path.isfile(x):
                    paths.append(x)
                    continue
                if isinstance(x, np.ndarray):
                    img = Image.fromarray(np.uint8(x)).convert("RGB")
                elif isinstance(x, Image.Image):
                    img = x.convert("RGB")
                else:
                    raise ValueError(f"Unsupported input {type(x)}")
                fp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                img.save(fp.name)
                paths.append(fp.name)
                fp.close()
            return load_and_transform_vision_data(paths, "cpu")
        finally:
            for p in paths:
                if p.startswith(tempfile.gettempdir()):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    def get_model(self, identifier):
        try:
            from imagebind.models import imagebind_model
            from imagebind.models.imagebind_model import ModalityType
        except ImportError as e:
            raise ImportError(
                "imagebind not installed. Add it via the project's requirements.txt:"
                " 'imagebind @ git+https://github.com/facebookresearch/ImageBind.git@main'"
            ) from e
        full = imagebind_model.imagebind_huge(pretrained=True).eval()
        # Wrap every vision-trunk block so block hook captures are (N, L, D)
        # instead of the trunk's native (L, N, D). Keeps the fix confined to
        # this wrapper file (no extractor or benchmarks changes).
        vt = full.modality_trunks[ModalityType.VISION]
        vt.blocks = nn.ModuleList(
            [_BatchFirstBlock(blk, is_first=(i == 0))
             for i, blk in enumerate(vt.blocks)]
        )
        return _ImageBindVision(full)

    def postprocess_fn(self, features):
        # After the block wrappers above, hook captures arrive as
        #   (B, 257, 1280)        for 4D image input
        #   (B, T, 257, 1280)     for 5D video input
        # Flatten the trailing (L=257, D=1280) pair, preserving B and the
        # optional T axis -> (B, 257*1280) or (B, T, 257*1280).
        if hasattr(features, 'ndim') and features.ndim >= 3:
            new_shape = tuple(features.shape[:-2]) + (-1,)
            features = features.reshape(new_shape)
        # The LAION/THINGS pipeline path hands the metric these features
        # unflattened, and rsa.compute_raw asserts 2D. Captures here can carry
        # singleton axes between B and D -- (224, 1, 1, 328960) -- which
        # crashed
        # every LAION and THINGS invocation for this model. Drop singleton axes
        # only; a genuine T>1 axis is left for the benchmark to handle. reshape
        # rather than squeeze so this holds for torch and numpy alike.
        while getattr(features, 'ndim', 0) > 2 and features.shape[1] == 1:
            features = features.reshape(
                (features.shape[0],) + tuple(features.shape[2:]))
        return features
