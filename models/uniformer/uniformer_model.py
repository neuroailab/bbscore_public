import torch
import torch.nn as nn

from mmaction.apis import init_recognizer
from mmengine.registry import init_default_scope
from mmengine.dataset import Compose, pseudo_collate


class UNIFORMER_MODEL(nn.Module):
    def __init__(self, config, checkpoint, device="cuda"):
        super().__init__()
        self.model = init_recognizer(config, checkpoint, device)
        self.model.eval()
        init_default_scope(self.model.cfg.get('default_scope', 'mmaction'))
        self._actual_T = None

    def forward(self, inputs):
        with torch.no_grad():
            data = inputs
            data["inputs"] = [d.to("cuda") for d in data["inputs"]]

            # Run data preprocessor for normalization + stacking
            preprocessed = self.model.data_preprocessor(data, False)
            batch_inputs = preprocessed['inputs']
            # batch_inputs shape: (B, num_clips, C, T, H, W)

            # Detect actual T from input and set on transformer
            actual_T = batch_inputs.shape[3]  # T dim in (B, nc, C, T, H, W)
            self.model.backbone.transformer.T = actual_T
            self._actual_T = actual_T

            # Reshape: (B, num_clips, C, T, H, W) -> (B*num_clips, C, T, H, W)
            batch_inputs = batch_inputs.view((-1,) + batch_inputs.shape[2:])

            # Run backbone only; skip cls_head to avoid num_segs
            # division error with non-standard frame counts
            feats = self.model.backbone(batch_inputs)
            return feats
