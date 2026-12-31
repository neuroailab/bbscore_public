import numpy as np
import torch
import torch.nn as nn

from models.gabor_filter.gabor_filter import (
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    GaborFilter,
)

# Tiling as pymoten's mk_moten_pyramid_params (Nishimoto et al. 2011;
# the static Gabor wavelet pyramid of Kay et al. 2008): envelope s.d. =
# 0.6 / frequency (capped at 0.3 image), centres 3.5 s.d. apart,
# quadrature pairs, energy then log. Frequencies in cycles / image
# (224 px = 8 deg, so 0.25-8 cycles / deg). 0 and 180 deg are the same
# filter for a still image.
SPATIAL_FREQUENCIES = (2, 4, 8, 16, 32, 64)
N_ORIENT = 8
SF_GAUSS_RATIO = 0.6
MAX_SPATIAL_ENV = 0.3
GABOR_SPACING = 3.5
EPS = 1e-5
IMAGE = 224


def tiling(sf, ratio=SF_GAUSS_RATIO, max_env=MAX_SPATIAL_ENV,
           spacing=GABOR_SPACING):
    """(envelope s.d., centres) along one axis, in image units (0-1)."""
    env = min(ratio / sf, max_env)
    n = max(np.floor(((1.0 - env * spacing) / (spacing * env)) / 2.0), 0)
    return env, env * spacing * np.arange(-n, n + 1) + 0.5


def srgb_to_lstar(rgb):
    """CIE L* (0-100) of sRGB in [0, 1], D65, as skimage rgb2lab."""
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4,
                      rgb / 12.92)
    y = 0.212671 * lin[:, 0] + 0.715160 * lin[:, 1] + 0.072169 * lin[:, 2]
    f = torch.where(y > 0.008856, y.clamp(min=1e-12) ** (1 / 3),
                    7.787 * y + 16 / 116)
    return 116 * f - 16


class Pyramid(nn.Module):
    """Static Gabor wavelet pyramid on L* luminance.

    Each filter is a pymoten spatial Gabor (Gaussian envelope x sin /
    cos carrier) over the whole 224 x 224 image, on pymoten's 0-1 pixel
    grid; the Gaussian and the carrier both factor over rows and
    columns, so the quadrature pair's response is the complex number
    y_env' L x_env. One change from pymoten: each filter is made
    zero-sum over the image (its mean over the image is subtracted), so
    uniform light drives nothing even where the image edge cuts the
    envelope (the widest filter reaches only 1.7 s.d. to the edge).

    output: log(|response| + 1e-5) per (frequency, orientation,
    position), 9,008 features; with orisum, log(sqrt(sum over the 8
    orientations of |response|^2) + 1e-5) per (frequency, position),
    1,126 features: the same filters with orientation summed out of the
    energy, as in Kay et al. 2013.

    Computed in double precision: BBScore's model registry switches
    TF32 on for every GPU matmul, and in TF32 the fine filters' small
    responses (a sum of large, cancelling terms) moved by up to 3.7
    across-image s.d.
    """

    def __init__(self, orisum=False, sfs=SPATIAL_FREQUENCIES,
                 n_orient=N_ORIENT, size=IMAGE):
        super().__init__()
        self.orisum, self.sfs = orisum, tuple(sfs)
        self.n_orient, self.size = n_orient, size
        grid = np.linspace(0, 1, size)
        self.info = []
        for s, sf in enumerate(self.sfs):
            env, centres = tiling(sf)
            dirs = np.arange(n_orient) * 180.0 / n_orient
            fh = -sf * np.cos(np.deg2rad(dirs)) * 2 * np.pi
            fv = sf * np.sin(np.deg2rad(dirs)) * 2 * np.pi
            # (1, pixel, centre)
            d = grid[None, :, None] - centres[None, None, :]
            gauss = np.exp(-d ** 2 / (2 * env ** 2))
            # (orient, pixel, centre)
            col = gauss * np.exp(1j * d * fh[:, None, None])
            row = gauss * np.exp(1j * d * fv[:, None, None])
            self.register_buffer(
                f"col{s}", torch.from_numpy(col).to(torch.complex128))
            self.register_buffer(
                f"row{s}", torch.from_numpy(row).to(torch.complex128))
            # image mean of each filter = mean(row) * mean(col)
            mean = row.mean(1)[:, :, None] * col.mean(1)[:, None, :]
            self.register_buffer(
                f"mean{s}", torch.from_numpy(mean).to(torch.complex128))
            self.info.append(dict(sf=sf, env=env, centres=centres,
                                  n_pos=len(centres) ** 2))
        self.output = nn.Identity()

    def complex_responses(self, lum):
        """Quadrature responses per frequency.

        List of (B, orient, row centre, col centre); real part = cos
        filter, imaginary part = sin filter (pymoten's signs).
        """
        lum = lum.to(torch.complex128)
        total = lum.sum((1, 2))
        out = []
        for s in range(len(self.sfs)):
            row, col = getattr(self, f"row{s}"), getattr(self, f"col{s}")
            r = torch.einsum("opi,bpq,oqj->boij", row, lum, col)
            out.append(
                r - total[:, None, None, None] * getattr(self, f"mean{s}"))
        return out

    def forward(self, x):
        std = torch.tensor(NORMALIZE_STD, device=x.device)
        mean = torch.tensor(NORMALIZE_MEAN, device=x.device)
        rgb = (x.double() * std[None, :, None, None]
               + mean[None, :, None, None]).clamp(0, 1)
        feats = []
        for r in self.complex_responses(srgb_to_lstar(rgb)):
            e = r.abs() ** 2
            if self.orisum:
                e = e.sum(1)
            feats.append(torch.log(torch.sqrt(e) + EPS).flatten(1))
        f = torch.cat(feats, 1).float()
        return self.output(f[:, :, None, None])


class GaborPyramid(GaborFilter):
    """Gabor wavelet pyramids.

    gabor_pyramid: static Gabor wavelet pyramid (Kay et al. 2008 /
    pymoten), 6 frequencies x 8 orientations, quadrature energy, log.
    gabor_pyramid_orisum: the same filters with orientation summed out.
    Same preprocessing as the Gabor banks (224 px = 8 deg).
    """

    def __init__(self):
        super().__init__()
        self.model_mappings = {
            "gabor_pyramid": {"orisum": False},
            "gabor_pyramid_orisum": {"orisum": True},
        }

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(
                f"Unknown identifier: {identifier}. "
                f"Available: {list(self.model_mappings.keys())}"
            )
        self.model = Pyramid(**self.model_mappings[identifier]).eval()
        return self.model
