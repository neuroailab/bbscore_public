"""
LAION-fMRI loader (shared-pool, cross-subject voxel concatenation).

LAION-fMRI (Hebart lab / re:vision initiative; Zerbe et al. 2026) is a
deeply-sampled 7T fMRI dataset of brain responses to ~25 000 natural images
across 5 subjects. Of those, **1 492 images are shared across all subjects**
with up to 12 repeats — a clean, cross-subject-common noise-ceiling pool. This
loader follows the existing BBScore fMRI pattern (``data/THINGSfMRI.py`` /
``data/NSDShared.py``): use the *shared* pool, concatenate voxels across
subjects (images are the aligned axis), and score against the **held-out**
shared test images defined by the official ``tau`` split.

At **runtime** nothing is pulled from the gated source: the prebuilt artifacts
live in a public Google Cloud Storage bucket and are fetched anonymously::

    gs://bbscore_datasets/laion/splits.json         # split id lists
    gs://bbscore_datasets/laion/<sub>_shared_assembly_v2.npz
    gs://bbscore_datasets/laion/task-images_metadata.csv  # name → row
    gs://bbscore_datasets/laion/task-images_stimuli.h5    # JPEG bytes

So the benchmark needs neither the ``laion_fmri`` package nor the LAION-fMRI
Data Use Agreement to run — it downloads the assembly + stimuli for each subject
straight from the bucket (cached locally under ``SCIKIT_LEARN_DATA/laion_fmri``,
overridable via ``LAION_FMRI_DIR``; an optional read-only master cache named by
``LAION_FMRI_MASTER_DIR`` is used as a fast-path if set).

The artifacts above were produced **once** from the gated source via the
official ``laion_fmri`` Python package (the canonical interface that handles the
volumetric NIfTI → masked-voxel conversion, ROI resampling, noise ceilings, and
the train/test splits)::

    pip install "laion-fmri @ git+https://github.com/ViCCo-Group/LAION-fMRI.git@main"
    laion-fmri config --data-dir <your LAION cache dir>
    laion-fmri download --subject all          # public derivatives (no creds)
    laion-fmri download-stimuli                # gated raw images (needs DUA)

The betas/ceilings/ROIs are public (CC0); the raw stimulus images are gated
behind the Data Use Agreement. The cache build (``_build_subject_cache``) keeps
only the shared pool on the visual-ROI union (``get_betas(roi="all")`` → ~16.5 k
voxels) and is the only path that imports the package; rerun it (overwrite=True)
to regenerate the npz, then re-upload to the bucket.

Identity model (verified against the installed package): the events-TSV
``label`` column is the per-trial stimulus id; it equals the stimulus
``image_name`` (HDF5 key) and the official split ids. So betas key on ``label``,
images key on the same string, and ``get_train_test_ids`` ids line up with both
— no separate id mapping is needed, and the assembly never touches the gated
stimulus metadata (only the stimulus *set* does).
"""
from __future__ import annotations

import json
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.base import BaseDataset

# torch / PIL / torchvision imported lazily inside the stimulus class so the
# assembly loader can run in build/analysis scripts without a GUI image stack.

LAION_SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]

# Optional read-only master build cache (e.g. a shared copy on a lab cluster).
# Unset by default; set LAION_FMRI_MASTER_DIR to use it as a fast-path.
DEFAULT_CACHE_ROOT = os.environ.get("LAION_FMRI_MASTER_DIR") or None

DEFAULT_SPLIT_NAME = "tau"
DEFAULT_POOL = "shared"
# Keep voxels whose cross-session noise ceiling exceeds this fraction of EV
# (0.2 == 20 % EV — matches the THINGS-fMRI / NSD-equivalent floor).
DEFAULT_NC_FLOOR = 0.2

# Every individual ROI the dataset exposes (the canonical 40 BIDS-clean names,
# verified against ``Subject.get_available_rois()`` on the cluster). The
# Assembly actually *discovers* the ROI set per subject at build time via
# ``get_available_rois()`` and builds one binary ``voxel_table`` column per
# real name (robust to upstream ROI-set changes / per-subject differences);
# this list is the canonical default the benchmark uses to lay out
# ``REPORTED_REGIONS`` before any subject is loaded.
LAION_ROIS: List[str] = [
    # retinotopy
    "V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "V3A", "V3B", "hV4",
    "LO1", "LO2", "TO1", "TO2", "VO1", "VO2", "IPS0", "SPCS", "IPCS",
    # face
    "OFA", "FFA1", "FFA2", "pSTSfaces",
    # body
    "EBA", "FBA",
    # place
    "PPA", "OPA", "MPA",
    # character / words
    "VWFA1", "VWFA2", "mfswords", "pSTSwords",
    # object
    "LO1", "LO2", "lobjects", "vobjects",
    # motion
    "MT", "MST",
    # laion visual-stream parcels
    "laiongeneral", "laionEVC", "laiondorsal", "laionlateral", "laionventral",
]
# (de-dup while preserving order — LO1/LO2 appear under both retinotopy and
# object categories upstream)
LAION_ROIS = list(dict.fromkeys(LAION_ROIS))


# Public bucket holding the prebuilt runtime artifacts (anonymous read).
GCS_BUCKET = "bbscore_datasets"
GCS_PREFIX = "laion"
GCS_SPLITS = "splits.json"
GCS_METADATA = "task-images_metadata.csv"
GCS_STIMULI = "task-images_stimuli.h5"


def _gcs_url(name: str) -> str:
    return f"gs://{GCS_BUCKET}/{GCS_PREFIX}/{name}"


def _assembly_name(subject: str, pool: str = DEFAULT_POOL) -> str:
    # v2 adds what the ceiling needs: per-voxel ncsnr2 and per-image
    # trial counts. v1 held only the Allrep noise ceiling fraction.
    return f"{subject}_{pool}_assembly_v2.npz"


def _cache_root() -> str:
    """Local cache directory for the GCS-fetched LAION artifacts.

    ``LAION_FMRI_DIR`` overrides; otherwise the standard BBScore data home
    (``SCIKIT_LEARN_DATA``) is used so LAION lands beside the other benchmark
    data. The optional master build cache is only ever read (see
    ``_master_path`` / ``_ensure_local``), never written at runtime.
    """
    env = os.environ.get("LAION_FMRI_DIR")
    if env:
        return env
    from sklearn.datasets import get_data_home
    return os.path.join(get_data_home(), "laion_fmri")


def _master_path(rel: str) -> Optional[str]:
    """A path inside the read-only master build cache (None if unset)."""
    if not DEFAULT_CACHE_ROOT:
        return None
    return os.path.join(DEFAULT_CACHE_ROOT, rel)


def _gcs_download(gcs_url: str, dest: str) -> str:
    """Anonymous GCS download to ``dest`` (atomic via .part rename)."""
    from google.cloud import storage
    from google.auth.credentials import AnonymousCredentials
    bucket_name, blob_name = gcs_url[len("gs://"):].split("/", 1)
    client = storage.Client(
        credentials=AnonymousCredentials(), project="none")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    client.bucket(bucket_name).blob(blob_name).download_to_filename(tmp)
    os.replace(tmp, dest)
    return dest


def _ensure_local(filename: str, gcs_url: str,
                  master_rel: Optional[str] = None) -> str:
    """Return a local path to ``filename``, fetching it if needed.

    Resolution order: (1) the runtime cache (``LAION_FMRI_DIR`` / data home),
    (2) the optional read-only master build cache, (3) anonymous GCS download into
    the runtime cache.
    """
    local = os.path.join(_cache_root(), filename)
    if os.path.exists(local):
        return local
    if master_rel:
        mp = _master_path(master_rel)
        if mp and os.path.exists(mp):
            return mp
    return _gcs_download(gcs_url, local)


_SPLITS_CACHE: Optional[dict] = None


def _load_splits() -> dict:
    """Load (and cache) the GCS-baked split id lists (tau train/test + ood)."""
    global _SPLITS_CACHE
    if _SPLITS_CACHE is None:
        path = _ensure_local(GCS_SPLITS, _gcs_url(GCS_SPLITS),
                             master_rel=GCS_SPLITS)
        with open(path) as f:
            _SPLITS_CACHE = json.load(f)
    return _SPLITS_CACHE


def _configure_package_data_dir() -> None:
    """Point the laion_fmri package at our cache root (idempotent).

    ``laion_fmri.set_data_dir`` (alias of ``config.dataset_initialize``)
    requires the directory to already exist, so create it first.
    """
    root = _cache_root()
    try:
        os.makedirs(root, exist_ok=True)
    except OSError:
        pass
    try:
        import laion_fmri
        laion_fmri.set_data_dir(root)
    except Exception:
        # If it can't be set programmatically (e.g. read-only home for the
        # persisted config), the user's prior ``laion-fmri config --data-dir``
        # already pinned it.
        pass


# Splits the GCS-baked ``splits.json`` (tau/shared) serves. The benchmark
# fits once on ``train`` and scores the two held-out sets — the in-distribution
# ``regular`` (tau test) and the ``ood`` set — separately:
#   train     → 897 in-distribution training images
#   test/regular → 224 in-distribution held-out test ("regular")
#   ood       → 371 out-of-distribution held-out test
#   test_all  → regular + ood = 595 (one combined test stimulus set; the
#               benchmark partitions it back into regular/ood by image id)
#   all       → train + regular + ood = 1 492
VALID_SPLITS = ("train", "test", "regular", "ood", "test_all", "all")


def _split_image_names(split: str) -> List[str]:
    """Ordered ``image_name`` list for a split (shared between StimulusSet and
    Assembly so feature rows align with target rows).

    The ids are the events-TSV ``label`` strings (e.g.
    ``shared_12rep_LAION_cluster_1006_i0.jpg``) that the assembly keys betas on
    and the stimulus set keys images on. Each block is independently sorted;
    ``test_all`` is the regular block followed by the ood block (the benchmark
    re-partitions by id membership, not by position, so ordering is robust).
    """
    s = _load_splits()
    tau_train = list(s["tau_train"])
    tau_test = list(s["tau_test"])
    ood_test = list(s["ood_test"])
    if split == "train":
        return tau_train
    if split in ("test", "regular"):
        return tau_test
    if split == "ood":
        return ood_test
    if split == "test_all":
        return tau_test + ood_test
    if split == "all":
        return tau_train + tau_test + ood_test
    raise ValueError(
        f"split must be one of {VALID_SPLITS}; got {split!r}")


# ---------------------------------------------------------------------------
# Stimulus set
# ---------------------------------------------------------------------------

class LAIONfMRIStimulusSet(BaseDataset):
    """LAION-fMRI shared-pool stimulus images for one split.

    Iteration order matches the deterministic ``_split_image_names`` ordering
    the assembly uses internally, so train/test rows align automatically when
    the matching ``LAIONfMRIStimulusSet*`` subclass and assembly ``split`` are
    used together.

    The raw images are DUA-gated; they must already be downloaded (see module
    docstring) via ``laion-fmri download-stimuli``.
    """

    SPLIT: str = "train"  # 'train' | 'test' — overridden by subclasses
    SPLIT_NAME: str = DEFAULT_SPLIT_NAME
    POOL: str = DEFAULT_POOL

    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        super().__init__(root_dir or _cache_root())
        self.overwrite = overwrite
        self.preprocess = preprocess or self._default_preprocess()
        self._image_names: Optional[List[str]] = None
        # GCS stimulus H5 + name→row map, opened lazily per-process so the
        # h5py handle is never inherited across a DataLoader fork.
        self._name_to_idx: Optional[dict] = None
        self._h5 = None
        self._images_ds = None
        self._h5_pid: Optional[int] = None

    @staticmethod
    def _default_preprocess() -> Callable:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _bootstrap(self) -> None:
        if self._image_names is None:
            self._image_names = _split_image_names(self.SPLIT)
        # Open the H5 (and build the name→row map) once per process. Reopening
        # on a PID change stops DataLoader workers sharing a forked handle.
        pid = os.getpid()
        if self._h5 is None or self._h5_pid != pid:
            if self._name_to_idx is None:
                meta_path = _ensure_local(
                    GCS_METADATA, _gcs_url(GCS_METADATA),
                    master_rel=os.path.join("stimuli", GCS_METADATA))
                meta = pd.read_csv(meta_path)
                self._name_to_idx = {
                    str(n): i for i, n in
                    enumerate(meta["image_name"].astype(str))}
            h5_path = _ensure_local(
                GCS_STIMULI, _gcs_url(GCS_STIMULI),
                master_rel=os.path.join("stimuli", GCS_STIMULI))
            import h5py
            self._h5 = h5py.File(h5_path, "r")
            self._images_ds = self._h5["images"]
            self._h5_pid = pid

    def _load_image(self, image_name: str):
        """Return a decoded PIL.Image for ``image_name``.

        The stimulus H5 stores one JPEG-byte array per row of the metadata CSV;
        ``image_name`` (== the events ``label`` == the split id) maps to that
        row via ``_name_to_idx``. Mirrors the package's
        ``Image.open(BytesIO(bytes))`` decode without needing ``laion_fmri``.
        """
        from io import BytesIO
        from PIL import Image
        idx = self._name_to_idx.get(image_name)
        if idx is None:
            raise KeyError(
                f"{image_name!r} not found in stimulus metadata")
        raw = np.asarray(self._images_ds[idx], dtype=np.uint8)
        return Image.open(BytesIO(raw.tobytes()))

    def __len__(self) -> int:
        self._bootstrap()
        return len(self._image_names)

    def __getitem__(self, idx):
        from PIL import Image
        self._bootstrap()
        try:
            img = self._load_image(self._image_names[idx])
        except Exception as e:
            raise FileNotFoundError(
                f"Could not load stimulus {self._image_names[idx]!r} from the "
                f"GCS stimulus H5 ({_gcs_url(GCS_STIMULI)}). The bucket is "
                f"public; check network access / the local cache. ({e})")
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        return self.preprocess(img.convert("RGB"))


class LAIONfMRIStimulusSetTrain(LAIONfMRIStimulusSet):
    """Shared-pool training images (tau: 897)."""
    SPLIT = "train"


class LAIONfMRIStimulusSetTest(LAIONfMRIStimulusSet):
    """In-distribution ("regular") held-out shared-pool test images (224).
    Repeats are averaged in the assembly so one image-aligned response is
    returned per image."""
    SPLIT = "test"


class LAIONfMRIStimulusSetOOD(LAIONfMRIStimulusSet):
    """Out-of-distribution held-out shared-pool test images (371)."""
    SPLIT = "ood"


class LAIONfMRIStimulusSetTestAll(LAIONfMRIStimulusSet):
    """Combined held-out test set = regular (224) + ood (371) = 595. The
    benchmark extracts features once over this set and partitions them back
    into the regular / ood subsets by image id before scoring."""
    SPLIT = "test_all"


# ---------------------------------------------------------------------------
# laion_fmri package helpers
# ---------------------------------------------------------------------------

# Subject-level aggregate noise-ceiling ``desc`` tokens, in preference order.
# The shared images carry up to 12 repeats, so the all-rep / 12-rep aggregate
# is the right cross-session ceiling for the held-out shared set.
_NC_DESC_PREFERENCE = (
    "NoiseceilingAllrep", "Noiseceiling12rep", "Noiseceiling4rep",
)


def _cross_session_ceiling(sub, mask_query: str = "all") -> np.ndarray:
    """Per-voxel cross-session noise ceiling, restricted to ``mask_query``
    (default the visual-ROI union), aligned with ``get_betas(roi=mask_query)``.

    Uses the subject-level aggregate NC map (``desc-Noiseceiling*rep``), trying
    the all-rep aggregate first and falling back through the rep variants.
    """
    last_err: Optional[Exception] = None
    for desc in _NC_DESC_PREFERENCE:
        try:
            nc = sub.get_noise_ceiling(desc=desc, roi=mask_query)
            nc = np.asarray(nc, dtype=np.float64).ravel()
            if nc.size:
                return nc
        except Exception as e:  # not downloaded / unknown desc → try next
            last_err = e
            continue
    raise RuntimeError(
        "Could not load a subject-level aggregate noise ceiling "
        f"(tried desc in {_NC_DESC_PREFERENCE}); last error: {last_err}. "
        "Run `laion-fmri download --subject <sub> --desc NoiseceilingAllrep "
        "--suffix statmap --extension nii.gz`.")


def _ceiling_fraction(nc: np.ndarray) -> np.ndarray:
    """Normalize a noise-ceiling array to a 0–1 EV fraction (handles both the
    0–100 % and already-fractional conventions)."""
    nc = np.asarray(nc, dtype=np.float64)
    if np.nanmax(nc) > 1.5:
        nc = nc / 100.0
    return np.clip(nc, 0.0, 1.0)


# Noise ceiling map of the images shown exactly this many times.
_NC_FIXED_DESC, _NC_FIXED_REPS = "Noiseceiling12rep", 12


def _ncsnr_squared(sub, mask_query: str = "all") -> np.ndarray:
    """Per-voxel ncsnr**2: signal over noise variance of one trial.

    From the 12-repeat noise ceiling map, the NSD estimator (Allen et
    al., 2022) on the images shown exactly 12 times:
    NC = ncsnr**2 / (ncsnr**2 + 1/12). That map is the one with a
    known repeat count, so it inverts exactly. The Allrep map pools
    every repeated image (about 5 trials each) and is not the
    reliability of any scored set.
    """
    nc = sub.get_noise_ceiling(desc=_NC_FIXED_DESC, roi=mask_query)
    f = np.clip(_ceiling_fraction(np.ravel(nc)), 0.0, 0.999)
    return f / (_NC_FIXED_REPS * (1.0 - f))


def reliability_of_mean(ncsnr2: np.ndarray, n_trials: np.ndarray
                        ) -> np.ndarray:
    """Reliability rho of each voxel's trial mean over a set of images.

    rho = ncsnr2 / (ncsnr2 + h), h = mean over the images of 1/n,
    n = trials of that image (NSD formula, Allen et al., 2022). rho
    bounds R**2; metrics convert it per score kind.
    """
    h = float(np.mean(1.0 / np.asarray(n_trials, dtype=np.float64)))
    ncsnr2 = np.asarray(ncsnr2, dtype=np.float64)
    return ncsnr2 / (ncsnr2 + h)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

class LAIONfMRIAssembly(BaseDataset):
    """Shared-pool single-trial betas + per-voxel ROI/ceiling metadata, with
    cross-subject voxel concatenation.

    Args:
        root_dir: cache directory (defaults to the runtime cache).
        subjects: which subjects to include (default: all 5).
        split: 'train' (897) | 'test'/'regular' (224 in-distribution) | 'ood'
            (371 out-of-distribution) | 'test_all' (regular+ood = 595) | 'all'
            (1 492). All held-out sets are disjoint from train.
        split_name: informational; the GCS-baked splits are tau / shared.
        pool: image pool ('shared').
        nc_floor: keep voxels with cross-session NC fraction > nc_floor.
        region_filter: optional ``(column, allowed_values)`` applied to the ROI
            voxel_table after the NC floor (e.g. ``('V1v', [1])``).
        overwrite: rebuild the per-subject npz cache.

    After ``get_assembly()`` the assembly exposes:
        ``self.voxel_table``           — concatenated ROI table for kept voxels
        ``self.image_filenames``       — image_name list in target row order
        ``self.subject_voxel_offsets`` — cumulative kept-voxel offsets/subject
        ``self.ceiling_for_images``    — ceiling for any image subset
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        subjects: List[str] = LAION_SUBJECTS,
        split: str = "train",
        split_name: str = DEFAULT_SPLIT_NAME,
        pool: str = DEFAULT_POOL,
        nc_floor: float = DEFAULT_NC_FLOOR,
        region_filter: Optional[Tuple[str, List]] = None,
        overwrite: bool = False,
    ):
        super().__init__(root_dir or _cache_root())
        self.subjects = list(subjects)
        if split not in VALID_SPLITS:
            raise ValueError(
                f"split must be one of {VALID_SPLITS}; got {split!r}")
        self.split = split
        self.split_name = split_name
        self.pool = pool
        self.nc_floor = float(nc_floor)
        self.region_filter = region_filter
        self.overwrite = overwrite
        self.voxel_table: Optional[pd.DataFrame] = None
        self.image_filenames: Optional[List[str]] = None
        self.subject_voxel_offsets: Optional[List[int]] = None
        # per subject: (ncsnr2 of the kept voxels, {image: n trials})
        self._ceiling_parts: Optional[List[Tuple[np.ndarray, dict]]] = None

    def __len__(self):
        raise NotImplementedError("Use get_assembly() instead.")

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")

    # ----- per-subject npz cache (full shared pool; split selected later) ----
    def _cache_path(self, subject: str) -> str:
        return os.path.join(
            self.root_dir, _assembly_name(subject, self.pool))

    def _build_subject_cache(self, subject: str) -> None:
        """Build + save the compact per-subject shared-pool artifact.

        Voxel axis = the visual-ROI union (``get_betas(roi="all")`` → the
        ~16.5 k voxels belonging to any ROI), which keeps the build tractable
        and gives a clean ROI partition. Averages repeats per shared ``label``
        across all sessions (memory-efficient running sum), attaches the
        cross-session aggregate ceiling and a binary ROI table, and applies the
        NC floor once on this consistent voxel axis.
        """
        from laion_fmri import load_subject
        _configure_package_data_dir()
        sub = load_subject(subject)

        # The visual-ROI union over the brain-mask voxel axis; betas, ceiling
        # and every ROI mask are projected onto it so all share one ordering.
        union = np.asarray(sub.get_roi_mask("all")).ravel().astype(bool)
        n_union = int(union.sum())

        sums: dict = {}      # label -> running sum vector (float64)
        counts: dict = {}    # label -> n trials
        for ses in sub.get_sessions():
            # roi="all" → the union voxel axis (consistent across sessions);
            # the NC floor is applied once, post-hoc, below.
            betas = np.asarray(sub.get_betas(session=ses, roi="all"),
                               dtype=np.float64)
            if betas.shape[1] != n_union:
                raise RuntimeError(
                    f"[{subject} {ses}] betas have {betas.shape[1]} voxels "
                    f"but the ROI union is {n_union}; axes misaligned.")
            trials = sub.get_trial_info(session=ses)
            labels = trials["label"].astype(str).values
            shared = np.array([s.startswith("shared_") for s in labels])
            for row in np.flatnonzero(shared):
                name = labels[row]
                vec = betas[row]
                if name in sums:
                    sums[name] += vec
                    counts[name] += 1
                else:
                    sums[name] = vec.copy()
                    counts[name] = 1

        if not sums:
            raise RuntimeError(
                f"[{subject}] found no shared-pool trials across sessions.")
        image_names = sorted(sums.keys())
        betas_avg = np.stack(
            [sums[n] / counts[n] for n in image_names]).astype(np.float32)

        # Cross-session aggregate ceiling on the same union axis + NC floor.
        ceiling_union = _cross_session_ceiling(sub, mask_query="all")
        if ceiling_union.shape[0] != n_union:
            raise RuntimeError(
                f"[{subject}] ceiling length {ceiling_union.shape[0]} != "
                f"union voxels {n_union}; voxel axes misaligned.")
        frac = _ceiling_fraction(ceiling_union)
        keep = frac > self.nc_floor
        if not keep.any():
            raise ValueError(
                f"[{subject}] NC floor {self.nc_floor} keeps 0 voxels.")

        # What the ceiling needs (see reliability_of_mean): ncsnr2 per
        # kept voxel and the trial count behind each image's mean.
        ncsnr2 = _ncsnr_squared(sub, mask_query="all")
        if ncsnr2.shape[0] != n_union:
            raise RuntimeError(
                f"[{subject}] 12rep map length {ncsnr2.shape[0]} != "
                f"union voxels {n_union}; voxel axes misaligned.")
        ncsnr2_kept = ncsnr2[keep].astype(np.float32)
        if not np.all(np.isfinite(ncsnr2_kept)):
            raise ValueError(
                f"[{subject}] {int(np.sum(~np.isfinite(ncsnr2_kept)))} "
                f"kept voxels have no 12rep noise ceiling.")
        n_trials = np.array([counts[n] for n in image_names],
                            dtype=np.int16)

        # Binary ROI table over the union axis, then subset to kept voxels.
        roi_table = self._build_roi_table(sub, union)
        betas_kept = betas_avg[:, keep]
        ceiling_kept = frac[keep].astype(np.float32)
        roi_table_kept = roi_table.iloc[np.flatnonzero(keep)].reset_index(
            drop=True)
        print(f"[LAION-fMRI {subject}] kept {int(keep.sum()):,} / "
              f"{keep.size:,} union voxels at NC fraction > {self.nc_floor}; "
              f"{len(image_names):,} shared images; "
              f"{roi_table_kept.shape[1]} ROI columns")

        os.makedirs(self.root_dir, exist_ok=True)
        tmp = self._cache_path(subject) + ".part.npz"
        np.savez(
            tmp,
            betas=betas_kept,
            image_names=np.array(image_names, dtype=object),
            nc_allrep=ceiling_kept,     # voxel floor only
            ncsnr2=ncsnr2_kept,
            n_trials=n_trials,
            roi_columns=np.array(list(roi_table_kept.columns), dtype=object),
            roi_values=roi_table_kept.values.astype(np.uint8),
        )
        os.replace(tmp, self._cache_path(subject))

    def _build_roi_table(self, sub, union: np.ndarray) -> pd.DataFrame:
        """One binary column per ROI the subject exposes, each projected onto
        the visual-ROI ``union`` axis (so it aligns with ``get_betas('all')``).

        ROI names are *discovered* via ``get_available_rois()`` rather than
        assumed, so the table reflects whatever the subject actually has.
        """
        n_union = int(union.sum())
        cols = {}
        for roi in sub.get_available_rois():
            try:
                mask_full = np.asarray(
                    sub.get_roi_mask(roi)).ravel().astype(bool)
            except Exception:
                print(f"[LAION-fMRI] ROI {roi!r} not available; skipping.")
                continue
            if mask_full.shape[0] != union.shape[0]:
                print(f"[LAION-fMRI] ROI {roi!r} mask length "
                      f"{mask_full.shape[0]} != brain voxels "
                      f"{union.shape[0]}; skipping.")
                continue
            col = mask_full[union]              # project onto the union axis
            if col.shape[0] != n_union:
                continue
            cols[roi] = col.astype(np.uint8)
        if not cols:
            raise RuntimeError(
                "No ROI masks could be built — check get_available_rois / "
                "get_roi_mask on the installed laion_fmri.")
        return pd.DataFrame(cols)

    def _resolve_cache(self, subject: str) -> str:
        """Path to the per-subject npz, fetching it if needed.

        Order: runtime cache → optional master fast-path → anonymous GCS download.
        Only if all of those fail (no network + no package data) do we rebuild
        from betas, which requires ``laion_fmri`` + the downloaded betas.
        """
        local = self._cache_path(subject)
        if os.path.exists(local):
            return local
        master = _master_path(_assembly_name(subject, self.pool))
        if master and os.path.exists(master):
            return master
        try:
            return _gcs_download(
                _gcs_url(_assembly_name(subject, self.pool)), local)
        except Exception as e:
            print(f"[LAION-fMRI] GCS fetch failed for {subject} ({e}); "
                  f"rebuilding from betas (needs laion_fmri + betas).")
            self._build_subject_cache(subject)
            return local

    def _load_subject_cache(self, subject: str
                            ) -> Tuple[np.ndarray, List[str], np.ndarray,
                                       np.ndarray, pd.DataFrame]:
        if self.overwrite:
            self._build_subject_cache(subject)
            path = self._cache_path(subject)
        else:
            path = self._resolve_cache(subject)
        with np.load(path, allow_pickle=True) as z:
            betas = z["betas"]
            image_names = [str(n) for n in z["image_names"]]
            ncsnr2 = z["ncsnr2"]
            n_trials = z["n_trials"]
            roi_cols = [str(c) for c in z["roi_columns"]]
            roi_vals = z["roi_values"]
        roi_table = pd.DataFrame(roi_vals, columns=roi_cols)
        return betas, image_names, ncsnr2, n_trials, roi_table

    # ----- public API -----
    def get_assembly(
        self, subjects: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return ``(target, ceiling, stratify)``.

        * ``target``   : (T, V_concat) float32 — T images for the split,
                         voxels concatenated across subjects.
        * ``ceiling``  : (V_concat,) float32 — reliability rho of each
                         voxel's trial mean over this split's images
                         (see ``ceiling_for_images``).
        * ``stratify`` : None.

        Side-effects: voxel_table, image_filenames, subject_voxel_offsets.
        """
        subs = subjects or self.subjects
        want = _split_image_names(self.split)

        per_betas, per_ncsnr2, per_vtable = [], [], []
        per_trials = []
        for s in subs:
            betas, names, ncsnr2, n_trials, roi_table = \
                self._load_subject_cache(s)
            idx = {n: i for i, n in enumerate(names)}
            missing = [n for n in want if n not in idx]
            if missing:
                raise RuntimeError(
                    f"[{s}] missing {len(missing)} split images in cache "
                    f"(first 3: {missing[:3]}); rebuild with overwrite=True.")
            order = [idx[n] for n in want]
            per_betas.append(betas[order])
            per_ncsnr2.append(ncsnr2)
            per_trials.append(dict(zip(names, n_trials.tolist())))
            vt = roi_table.copy()
            vt["subject"] = s
            per_vtable.append(vt)

        # Optional ROI/region filter on the voxel_table (per-subject, pre-concat
        # so offsets stay correct).
        if self.region_filter is not None:
            col, allowed = self.region_filter
            for i, vt in enumerate(per_vtable):
                if col not in vt.columns:
                    raise KeyError(
                        f"region_filter col '{col}' not in voxel table; "
                        f"available: {list(vt.columns)[:30]}")
                keep = vt[col].isin(allowed).values
                per_betas[i] = per_betas[i][:, keep]
                per_ncsnr2[i] = per_ncsnr2[i][keep]
                per_vtable[i] = vt.iloc[np.flatnonzero(keep)].reset_index(
                    drop=True)

        target = np.concatenate(per_betas, axis=1).astype(np.float32)

        offsets = [0]
        for b in per_betas:
            offsets.append(offsets[-1] + b.shape[1])
        self.subject_voxel_offsets = offsets
        self.voxel_table = pd.concat(per_vtable, ignore_index=True)
        self.image_filenames = want
        self._ceiling_parts = list(zip(per_ncsnr2, per_trials))
        return target, self.ceiling_for_images(want), None

    def ceiling_for_images(self, image_names: List[str]) -> np.ndarray:
        """Ceiling rho per voxel for a mean over these images' trials.

        Pass the images that are scored. The regular test images were
        shown about 11 times each and the ood ones about 4, so each
        set gets its own ceiling. Each subject uses its own trial
        counts. rho bounds R**2; metrics convert it per score kind
        (metrics.utils.ceiling_for). Voxels are in get_assembly order,
        so call get_assembly first.
        """
        if self._ceiling_parts is None:
            raise RuntimeError("Call get_assembly() first.")
        rho = [reliability_of_mean(ncsnr2, [n_by_image[n]
                                            for n in image_names])
               for ncsnr2, n_by_image in self._ceiling_parts]
        return np.clip(np.concatenate(rho), 0.0, 1.0).astype(np.float32)
