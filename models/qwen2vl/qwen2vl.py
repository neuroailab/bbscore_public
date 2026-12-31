"""Qwen2-VL wrapper — vision tower of the multimodal VLM.

Returns intermediate ViT block representations from the 675M-param
vision encoder (32 blocks, embed_dim=1280, shared across 2B and 7B
LLM variants). Hookable layer names: ``blocks.N`` (N = 0..31).

The vision tower uses sequence-packed attention (cu_seqlens) instead
of batch-first layout. _BatchedBlock wraps each block so that hooks
capture (B, num_patches, embed_dim) — the shape the extractor expects.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor


class _BatchedBlock(nn.Module):
    """Wraps a Qwen2VLVisionBlock to reshape output to (B, N, D)."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self._batch_size = 1

    def forward(self, hidden_states, **kwargs):
        out = self.block(hidden_states, **kwargs)
        return out.reshape(self._batch_size, -1, out.shape[-1])


class _Qwen2VLVision(nn.Module):
    """Qwen2-VL vision tower for hook-based feature extraction."""

    def __init__(self, visual, input_size, patch_size=14,
                 temporal_patch_size=2):
        super().__init__()
        self.patch_embed = visual.patch_embed
        self.rotary_pos_emb = visual.rotary_pos_emb
        self.blocks = nn.ModuleList(
            [_BatchedBlock(blk) for blk in visual.blocks])
        self.merger = visual.merger
        self.spatial_merge_size = visual.spatial_merge_size

        self._patch_size = patch_size
        self._temporal_patch_size = temporal_patch_size
        h_patches = input_size // patch_size
        w_patches = input_size // patch_size
        self.register_buffer(
            '_grid_thw',
            torch.tensor([[1, h_patches, w_patches]], dtype=torch.long))

    def _image_to_patches(self, x):
        B, C, H, W = x.shape
        tp = self._temporal_patch_size
        ps = self._patch_size
        Hp, Wp = H // ps, W // ps
        x = x.unsqueeze(2).expand(-1, -1, tp, -1, -1)
        x = x.reshape(B, C, tp, Hp, ps, Wp, ps)
        x = x.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        return x.reshape(B * Hp * Wp, C * tp * ps * ps)

    def _rot_pos_emb(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw:
            hpos = torch.arange(
                h, device=grid_thw.device).unsqueeze(1).expand(-1, w)
            hpos = hpos.reshape(
                h // self.spatial_merge_size, self.spatial_merge_size,
                w // self.spatial_merge_size, self.spatial_merge_size,
            ).permute(0, 2, 1, 3).flatten()
            wpos = torch.arange(
                w, device=grid_thw.device).unsqueeze(0).expand(h, -1)
            wpos = wpos.reshape(
                h // self.spatial_merge_size, self.spatial_merge_size,
                w // self.spatial_merge_size, self.spatial_merge_size,
            ).permute(0, 2, 1, 3).flatten()
            pos_ids.append(
                torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid = grid_thw[:, 1:].max()
        full_emb = self.rotary_pos_emb(max_grid)
        return full_emb[pos_ids].flatten(1)

    def forward(self, x):
        B = x.shape[0]
        grid_thw = self._grid_thw.repeat(B, 1)

        hidden_states = self._image_to_patches(x)
        hidden_states = self.patch_embed(hidden_states)

        rot = self._rot_pos_emb(grid_thw)
        emb = torch.cat((rot, rot), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for blk in self.blocks:
            blk._batch_size = B
            reshaped = blk(
                hidden_states, cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings)
            hidden_states = reshaped.reshape(-1, reshaped.shape[-1])

        return self.merger(hidden_states)


class Qwen2VL:
    """Qwen2-VL vision tower representation."""

    def __init__(self):
        self.model_mappings = {
            "QWEN2-VL-2B": "Qwen/Qwen2-VL-2B-Instruct",
            "QWEN2-VL-7B": "Qwen/Qwen2-VL-7B-Instruct",
        }
        self.input_size = 448
        self.static = True
        self._transform = None

    def preprocess_fn(self, input_data, fps=None):
        if self._transform is None:
            raise ValueError(
                "Transform not initialized. Call get_model() first.")

        size = (self.input_size, self.input_size)
        if isinstance(input_data, str) and os.path.isfile(input_data):
            img = Image.open(input_data).convert("RGB").resize(size)
        elif isinstance(input_data, np.ndarray):
            img = Image.fromarray(
                np.uint8(input_data)).convert("RGB").resize(size)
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

        if isinstance(img, list):
            tensors = [self._transform(i) for i in img]
            return torch.stack(tensors).half()
        return self._transform(img).unsqueeze(0).half()

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(f"Unknown identifier: {identifier}")
        name = self.model_mappings[identifier]
        full = Qwen2VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.float16,
            attn_implementation="eager",
        ).eval()

        self._transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]),
        ])

        visual = full.visual
        wrapper = _Qwen2VLVision(visual, self.input_size)
        del full
        return wrapper

    def postprocess_fn(self, features_np):
        batch_size = features_np.shape[0]
        if features_np.ndim >= 3:
            T = features_np.shape[1]
            return features_np.reshape(batch_size, T, -1)
        return features_np.reshape(batch_size, -1)
