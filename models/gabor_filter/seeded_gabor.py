import torch

from vonenet import VOneNet

from .gabor_filter import GaborFilter

# Smallest odd window keeping >= 99% of every gabor_filter_tiny
# filter's energy (vs a 401 px kernel); 25 px keeps under 90% for 10 of
# 128 filters.
FULL_WINDOW = 97

_TINY = {"noise_mode": None, "simple_channels": 64, "complex_channels": 64}


def filter_channel(w):
    """Colour channel each filter reads: (out, in, k, k) -> (out,)."""
    return w.abs().flatten(2).sum(2).argmax(1)


class SeededGabor(GaborFilter):
    """gabor_filter_tiny, built reproducibly, without two build quirks.

    VOneBlock's filter parameters are already fixed (numpy seed 0);
    only the colour channel each filter reads is drawn from torch's
    global generator, so that is seeded here. Both variants have
    colour_match; they differ in ksize:
      * colour_match: VOneBlock draws the channel separately for the
        two quadrature convolutions, so a complex unit can pool a
        cosine Gabor on one colour with a sine Gabor on another (42 of
        64 complex units at seed 0). With colour_match the second
        convolution's kernel is moved onto the first one's channel,
        giving a true energy unit.
      * ksize: 25 px (as gabor_filter_tiny) or FULL_WINDOW, which stops
        the low-frequency filters being cut off.
    Everything else is gabor_filter_tiny: 64 simple + 64 complex
    channels, stride 4, 224 px = 8 deg, k_exc 25, no noise, same
    preprocessing.
    """

    def __init__(self):
        super().__init__()
        self.model_mappings = {
            "gabor_filter_tiny_cmatch": {
                **_TINY, "ksize": 25, "colour_match": True},
            "gabor_filter_tiny_cmatch_fullwin": {
                **_TINY, "ksize": FULL_WINDOW, "colour_match": True},
        }

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(
                f"Unknown identifier: {identifier}. "
                f"Available: {list(self.model_mappings.keys())}"
            )
        config = self.model_mappings[identifier]
        with torch.random.fork_rng():
            torch.manual_seed(0)
            model = VOneNet(
                model_arch=None,
                simple_channels=config["simple_channels"],
                complex_channels=config["complex_channels"],
                noise_mode=config["noise_mode"],
                k_exc=25,
                ksize=config["ksize"],
                stride=4,
                image_size=224,
                visual_degrees=8,
            )
        if config["colour_match"]:
            self._match_colour(model)
        model.eval()
        self.model = model
        return self.model

    @staticmethod
    def _match_colour(block):
        """Move each q1 kernel onto its q0 kernel's colour channel."""
        q0 = block.simple_conv_q0.weight.data
        q1 = block.simple_conv_q1.weight.data
        ch0, ch1 = filter_channel(q0), filter_channel(q1)
        for i in range(q1.shape[0]):
            k = q1[i, ch1[i]].clone()
            q1[i].zero_()
            q1[i, ch0[i]] = k
