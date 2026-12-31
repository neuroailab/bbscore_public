import torch
import torch.nn as nn
from collections import OrderedDict
from phys_extractors.models.FitVid import fitvid

# Given sequence of images, predicts next latent


class FitVidEncoder(nn.Module):
    def __init__(self, weights_path, n_past=7):
        super().__init__()
        self.n_past = n_past
        self.model = fitvid.FitVid(n_past=n_past, train=False)
        params = torch.load(
            weights_path, map_location="cpu", weights_only=False)
        new_sd = OrderedDict()
        for k, v in params.items():
            name = k[7:] if k.startswith("module.") else k
            new_sd[name] = v
        self.model.load_state_dict(new_sd)
        print(f"Loaded parameters from {weights_path}")

    def forward(self, x):
        # get_model() wraps this module in .half(), but the extraction pipeline
        # feeds float32 (FITVID.preprocess_fn ends in ToDtype(torch.float32)),
        # and the vendored encoder makes more float32 internally -- fitvid.py's
        # `epsilon = torch.randn(var.shape)` has no dtype, so the latent z
        # promotes back to float32 before the decoder.  Cast the input and run
        # under autocast so every conv/linear matches the fp16 weights no
        # matter
        # where the float32 came from.  Staying in fp16 keeps these cells
        # consistent with the fitvid results already on disk.
        dtype = next(self.model.parameters()).dtype
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype,
                                             enabled=x.is_cuda):
            x = x.to(dtype)
            output = self.model(x, n_past=x.shape[1])
        features = output['h_preds']
        return features
