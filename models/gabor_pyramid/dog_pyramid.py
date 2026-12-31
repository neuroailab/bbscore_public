import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import brentq, minimize_scalar

from models.gabor_filter.gabor_filter import (
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    GaborFilter,
)

from .gabor_pyramid import (
    EPS,
    GABOR_SPACING,
    IMAGE,
    SPATIAL_FREQUENCIES,
    srgb_to_lstar,
    tiling,
)

# The Gabor pyramid (gabor_pyramid.py) with the filter shape swapped:
# at each of its frequencies, one balanced difference of Gaussians in
# place of the 8 orientations of Gabor. Everything else is the
# pyramid's: L* input, pymoten 0-1 grid, filters zero-sum over the
# image, energy then log, double precision.
#
# Matched per frequency, on the pixel grid, to the pyramid's Gabor at
# the image centre (orientation 0): the peak and the height of the
# energy's grating tuning curve (root mean square over grating phase).
# The DoG is one real filter; its energy is sqrt(2) |response|, the
# energy of a quadrature pair with the same DoG in both slots. At 64
# cycles / image the matched DoG (centre s.d. 0.56 px) is at the pixel
# limit: along the diagonal its peak is 5 % higher in frequency and
# 6 % higher in gain than along the axes. The other frequencies are
# round to 0.5 %.
#
# Tiling: pymoten's rule (centres 3.5 envelope s.d. apart) applied to
# the DoG's own size. A matched DoG is ~2.9 x narrower than the Gabor,
# so on the Gabor's centres it would leave most of the image between
# filters. Size is compared as the spread of the squared filter: a
# Gabor's squared envelope has s.d. env / sqrt(2), and the DoG's
# envelope-equivalent s.d. is the env that gives the same spread.

# Surround / centre width (Marr & Hildreth 1980): close to a Laplacian
# of Gaussian, the narrowest-band balanced DoG.
SURROUND_RATIO = 1.6
NYQUIST = (IMAGE - 1) / 2.0  # cycles / image on the 0-1 grid
N_K = 20001


def centred_tiling(env, spacing=GABOR_SPACING):
    """Centres along one axis, by pymoten's rule.

    In image units, for a filter of envelope s.d. env.
    """
    n = max(np.floor(((1.0 - env * spacing) / (spacing * env)) / 2.0), 0)
    return env * spacing * np.arange(-n, n + 1) + 0.5


def energy_env(sc, ss):
    """Envelope-equivalent s.d. of the balanced DoG G(sc) - G(ss).

    G are unit-volume 2-D Gaussians. Returns sqrt(2) x the per-axis
    s.d. of the squared filter.
    """
    terms = [(sc, sc, 1.0), (ss, ss, 1.0), (sc, ss, -2.0)]
    e = sum(w / (a * a + b * b) for a, b, w in terms)
    m = sum(w / (a * a + b * b) * a * a * b * b / (a * a + b * b)
            for a, b, w in terms)
    return float(np.sqrt(2.0 * m / e))


def gauss1d(grid, centres, sigma):
    """Unit-area 1-D Gaussians, (pixel, centre)."""
    d = grid[:, None] - centres[None, :]
    return np.exp(-d ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)


def peak(curve, ks):
    """Location and height of a tuning curve's maximum.

    Refined between grid points.
    """
    t = curve(ks)
    i = int(np.argmax(t))
    lo, hi = ks[max(i - 1, 0)], ks[min(i + 1, len(ks) - 1)]
    r = minimize_scalar(lambda k: -curve(np.array([k]))[0], bounds=(lo, hi),
                        method="bounded", options={"xatol": 1e-9 * ks[-1]})
    return float(r.x), float(-r.fun)


class Tuner:
    """Grating tuning of centre-position filters on the pyramid grid.

    Grating frequency k in cycles / image.
    """

    def __init__(self, size=IMAGE):
        self.grid = np.linspace(0, 1, size)
        self.size = size

    def dtft(self, p, k):
        return np.exp(-2j * np.pi * np.outer(k, self.grid)) @ p

    def gabor(self, sf, env):
        """Energy tuning of the pyramid's Gabor at the centre.

        RMS over phase, orientation 0, along its carrier:
        0.5 sqrt(|F(k)|^2 + |F(-k)|^2), F the transform of the zero-sum
        complex filter.
        """
        d = self.grid - 0.5
        g = np.exp(-d ** 2 / (2 * env ** 2))
        col = g * np.exp(-1j * 2 * np.pi * sf * d)
        m = g.mean() * col.mean()

        def transform(k):
            return (g.sum() * self.dtft(col, k)
                    - m * self.size * self.dtft(np.ones(self.size), k))
        return lambda k: 0.5 * np.sqrt(np.abs(transform(k)) ** 2
                                       + np.abs(transform(-k)) ** 2)

    def dog(self, sc, diagonal=False):
        """Energy tuning of the zero-sum centre DoG, gain 1.

        RMS over phase: |D(k)|, D the filter's transform, along an axis
        or the diagonal.
        """
        c = gauss1d(self.grid, np.array([0.5]), sc)[:, 0]
        s = gauss1d(self.grid, np.array([0.5]), SURROUND_RATIO * sc)[:, 0]
        m = c.mean() ** 2 - s.mean() ** 2
        one = np.ones(self.size)

        def transform(k):
            if diagonal:
                k = k / np.sqrt(2)
                return (self.dtft(c, k) ** 2 - self.dtft(s, k) ** 2
                        - m * self.dtft(one, k) ** 2)
            return (c.sum() * self.dtft(c, k) - s.sum() * self.dtft(s, k)
                    - m * self.size * self.dtft(one, k))
        return lambda k: np.abs(transform(k))


def match(sf, tuner=None):
    """DoG matched to the pyramid Gabor at frequency sf.

    Returns the centre s.d. (image units) and gain, with the peak
    locations and heights that show how close the match is.
    """
    tuner = tuner or Tuner()
    env = tiling(sf)[0]
    ks = np.linspace(sf / 20, min(4 * sf, NYQUIST), N_K)
    kg, hg = peak(tuner.gabor(sf, env), ks)
    # narrowing the DoG raises its peak until ~0.4 px, where the sampled
    # filter stops being a DoG and the peak falls back; so step down
    # from one period to 0.3 px and take the first crossing
    widths = np.geomspace(1.0 / sf, 0.3 / (IMAGE - 1), 80)
    i = next(i for i, s in enumerate(widths)
             if peak(tuner.dog(s), ks)[0] >= kg)
    assert i > 0, (sf, "DoG one period wide already peaks above the Gabor")
    sc = brentq(lambda s: peak(tuner.dog(s), ks)[0] - kg,
                widths[i], widths[i - 1], xtol=1e-14, rtol=1e-12)
    kd, hd = peak(tuner.dog(sc), ks)
    kdiag, hdiag = peak(tuner.dog(sc, diagonal=True), ks)
    return dict(sf=sf, gabor_env=env, gabor_peak=kg, gabor_height=hg,
                sigma_c=sc, sigma_s=SURROUND_RATIO * sc, gain=hg / hd,
                dog_peak=kd, dog_peak_diag=kdiag, diag_height=hdiag / hd,
                env=energy_env(sc, SURROUND_RATIO * sc))


class DoGPyramid(nn.Module):
    """Balanced-DoG pyramid on L* luminance, matched to the Gabor one.

    Each filter is a unit-area centre Gaussian minus a unit-area
    surround Gaussian (s.d. x 1.6), both over the whole 224 x 224 image
    on pymoten's 0-1 grid. Both factor over rows and columns, so the
    response is c_y' L c_x - s_y' L s_x, then the filter's image mean
    times the image total is subtracted (zero-sum over the image, as
    the Gabor pyramid).

    output: log(sqrt(2) x gain x |response| + 1e-5) per (frequency,
    position); frequencies as the Gabor pyramid, positions tiled on the
    DoG's own size.
    """

    def __init__(self, sfs=SPATIAL_FREQUENCIES, size=IMAGE):
        super().__init__()
        self.sfs, self.size = tuple(sfs), size
        grid = np.linspace(0, 1, size)
        tuner = Tuner(size)
        self.info = []
        for s, sf in enumerate(self.sfs):
            mt = match(sf, tuner)
            centres = centred_tiling(mt["env"])
            # (pixel, centre)
            c = gauss1d(grid, centres, mt["sigma_c"])
            u = gauss1d(grid, centres, mt["sigma_s"])
            self.register_buffer(
                f"c{s}", torch.from_numpy(c).to(torch.float64))
            self.register_buffer(
                f"u{s}", torch.from_numpy(u).to(torch.float64))
            # image mean of each filter, (row centre, col centre)
            mean = (c.mean(0)[:, None] * c.mean(0)[None, :]
                    - u.mean(0)[:, None] * u.mean(0)[None, :])
            self.register_buffer(
                f"mean{s}", torch.from_numpy(mean).to(torch.float64))
            self.info.append(dict(mt, centres=centres,
                                  n_pos=len(centres) ** 2))
        self.gains = [i["gain"] for i in self.info]
        self.output = nn.Identity()

    def responses(self, lum):
        """Linear DoG responses per frequency (gain 1).

        List of (B, row centre, col centre).
        """
        lum = lum.to(torch.float64)
        total = lum.sum((1, 2))
        out = []
        for s in range(len(self.sfs)):
            c, u = getattr(self, f"c{s}"), getattr(self, f"u{s}")
            r = (torch.einsum("pi,bpq,qj->bij", c, lum, c)
                 - torch.einsum("pi,bpq,qj->bij", u, lum, u))
            out.append(r - total[:, None, None] * getattr(self, f"mean{s}"))
        return out

    def forward(self, x):
        std = torch.tensor(NORMALIZE_STD, device=x.device)
        mean = torch.tensor(NORMALIZE_MEAN, device=x.device)
        rgb = (x.double() * std[None, :, None, None]
               + mean[None, :, None, None]).clamp(0, 1)
        feats = []
        for g, r in zip(self.gains, self.responses(srgb_to_lstar(rgb))):
            feats.append(
                torch.log(np.sqrt(2.0) * g * r.abs() + EPS).flatten(1))
        f = torch.cat(feats, 1).float()
        return self.output(f[:, :, None, None])


class DoGPyramidModel(GaborFilter):
    """dog_pyramid: the Gabor pyramid with DoGs in place of Gabors.

    At each frequency, one balanced DoG (same peak frequency and peak
    energy gain) replaces the 8 Gabors; tiled on the DoG's own size,
    energy, log. Same preprocessing as the Gabor banks (224 px = 8 deg).
    """

    def __init__(self):
        super().__init__()
        self.model_mappings = {"dog_pyramid": {}}

    def get_model(self, identifier):
        if identifier not in self.model_mappings:
            raise ValueError(
                f"Unknown identifier: {identifier}. "
                f"Available: {list(self.model_mappings.keys())}"
            )
        self.model = DoGPyramid(**self.model_mappings[identifier]).eval()
        return self.model
