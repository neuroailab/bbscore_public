"""
THINGS-fMRI loader.

Reads ICA-denoised single-trial betas + voxel/stimulus metadata directly
from the OpenNeuro deposit (ds004192/derivatives/ICA-betas), caches under
``SCIKIT_LEARN_DATA``, and applies filtering + cross-subject voxel
concatenation at load time. **No build step**; no GCS bucket; no per-region
subclasses. The voxel-metadata TSV that ships with the deposit *is* the
per-voxel region table — so we use those columns directly.

OpenNeuro paths (per subject)::

    s3://openneuro.org/ds004192/derivatives/ICA-betas/{sub}/voxel-metadata/
        {sub}_task-things_voxel-wise-responses.h5    (~13–16 GB; betas)
        {sub}_task-things_voxel-metadata.tsv          (~100 MB; 211k vox × 250 cols)
        {sub}_task-things_stimulus-metadata.tsv       (9 840 trials × 7 cols)

voxel-metadata columns we surface:
    voxel_id, voxel_x/y/z, subject_id
    nc_singletrial, nc_testset                  (% EV ceilings; 'n=1' and 'n=12-avg')
    splithalf_uncorrected, splithalf_corrected
    prf-eccentricity, prf-polarangle, prf-rsquared, prf-size
    V1, V2, V3, hV4, V3a, V3b, VO1, VO2, LO1 (prf), LO2 (prf), TO1, TO2  (binary)
    lEBA, rEBA, lFFA, rFFA, lOFA, rOFA, lSTS, rSTS,
    lPPA, rPPA, lRSC, rRSC, lTOS, rTOS, lLOC, rLOC                       (binary)
    IT                                                                    (binary; published)
    glasser-V1, glasser-MT, glasser-V8, …                                 (HCP-MMP parcels)

stimulus-metadata columns:
    trial_type ("train" | "test"), session, run, trial_id (0..9839),
    stimulus (e.g. "dog_12s.jpg"), concept ("dog")

(Catch trials are excluded by THINGS-data; not present here.)

Filter (load-time, default values):
    nc_testset > 20   → drop noise-floor voxels (≈ NSD-equivalent floor)
    region_filter=("V1", [1])   → optional; binary columns or named atlases

Cross-subject concat: all 3 subjects saw the same 8 640 train and 100 test
images. We sort each subject's trials by ``stimulus`` to align across
subjects, then stack voxels on axis 1 (NSD pattern). Result for the test
split is (100, V_concat) after averaging the 12 reps per image.
"""
from __future__ import annotations

import os
import zipfile
from typing import Callable, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

from data.base import BaseDataset

# torch / PIL / torchvision imported lazily inside the stimulus class so
# the assembly loader can be used in build/analysis scripts on systems
# whose libstdc++ doesn't satisfy Pillow 11's libLerc requirement.

THINGS_SUBJECTS = ["sub-01", "sub-02", "sub-03"]
DEFAULT_NC_TESTSET_FLOOR = 20.0  # % EV
_OPENNEURO_PREFIX = (
    "https://s3.amazonaws.com/openneuro.org/ds004192/"
    "derivatives/ICA-betas")

# THINGS image database — full version on OSF project jum2f
# (Hebart et al. 2019). The zip is password-protected; the password is
# published in OSF file j6a3m and is "things4all" — by using it the
# end-user agrees to the THINGS license (research-only, non-commercial,
# no redistribution; see https://osf.io/jum2f/).
# Catch images (Figshare+ 31422131) are not fetched here because the
# OpenNeuro ICA-betas derivative excludes catch trials.
_THINGS_IMAGES_ZIP_URL = "https://osf.io/download/rdxy2/"
_THINGS_IMAGES_ZIP_PASSWORD = b"things4all"


# ---------------------------------------------------------------------------
# Stimulus set
# ---------------------------------------------------------------------------

class THINGSfMRIStimulusSet(BaseDataset):
    """THINGS image stimuli for the fMRI task.

    Each trial is identified by ``stimulus`` filename (e.g.
    ``dog_12s.jpg``). The image set is fetched once from the OSF
    THINGS-1 deposit (jum2f / file rdxy2, 5 GB password-protected zip)
    and cached under ``<SCIKIT_LEARN_DATA>/things_images/object_images/``.

    Iteration order matches the alphabetic-by-filename order that
    ``THINGSfMRIAssembly`` uses internally, so train/test rows align
    automatically when the train/test ``THINGSfMRIStimulusSet*``
    subclass and the matching ``split`` are passed to
    ``THINGSfMRIAssembly``.
    """

    SPLIT: str = "train"  # 'train' | 'test' — overridden by subclasses

    def __init__(
        self,
        root_dir: Optional[str] = None,
        overwrite: bool = False,
        preprocess: Optional[Callable] = None,
    ):
        super().__init__(root_dir)
        self.overwrite = overwrite
        self.preprocess = preprocess or self._default_preprocess()
        self._image_dir: Optional[str] = None
        self._image_filenames: Optional[List[str]] = None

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

    # ----- shared cache root -----
    @staticmethod
    def _shared_cache_root() -> str:
        """Cache root shared across THINGSfMRI* classes (so Train/Test
        stimulus sets and the assembly all reuse the same 5 GB image
        cache and OpenNeuro derivatives instead of duplicating). Falls
        back to ``<SCIKIT_LEARN_DATA>/THINGSfMRI`` when env is set;
        otherwise to ``~/scikit_learn_data/THINGSfMRI`` (sklearn's
        default)."""
        from sklearn.datasets import get_data_home
        return os.path.join(get_data_home(), "THINGSfMRI")

    # ----- image database fetch / cache -----
    def _ensure_things_images(self) -> str:
        """Download + unzip the THINGS image database.

        Returns the absolute path to the unpacked
        ``<shared_root>/things_images`` directory (which contains
        ``object_images/<concept>/<concept>_<NN><variant>.jpg``). On
        cache hit returns immediately.
        """
        shared = self._shared_cache_root()
        os.makedirs(shared, exist_ok=True)
        out = os.path.join(shared, "things_images")
        object_images = os.path.join(out, "object_images")
        if (os.path.isdir(object_images)
                and len(os.listdir(object_images)) > 0
                and not self.overwrite):
            return out

        zip_path = os.path.join(shared, "images_THINGS.zip")
        if not os.path.exists(zip_path) or self.overwrite:
            print(f"[THINGS-fMRI] fetching THINGS image database "
                  f"({_THINGS_IMAGES_ZIP_URL}, ~5 GB)")
            # Avoid BaseDataset.fetch (which routes to self.root_dir)
            # since the image cache is shared across classes.
            self._http_download(_THINGS_IMAGES_ZIP_URL, zip_path)
        os.makedirs(out, exist_ok=True)
        print(f"[THINGS-fMRI] unzipping image database → {out}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out, pwd=_THINGS_IMAGES_ZIP_PASSWORD)
        return out

    def _ensure_metadata(self) -> str:
        """Download stimulus-metadata.tsv (any subject — they all share
        the same stimulus list). Returns local TSV path."""
        sub = THINGS_SUBJECTS[0]
        shared = self._shared_cache_root()
        local = os.path.join(
            shared, sub, f"{sub}_task-things_stimulus-metadata.tsv")
        if not os.path.exists(local) or self.overwrite:
            os.makedirs(os.path.dirname(local), exist_ok=True)
            url = _openneuro_url(sub, "stim-tsv")
            print(f"[THINGS-fMRI] fetching stimulus metadata ({url})")
            self._http_download(url, local)
        return local

    @staticmethod
    def _http_download(url: str, dest: str) -> None:
        """Stream-download a URL to ``dest`` (creating the parent dir
        if missing). Used for shared-cache fetches that bypass
        BaseDataset.fetch's class-scoped routing."""
        import urllib.request
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        with urllib.request.urlopen(url, timeout=60) as r, \
                open(tmp, "wb") as f:
            while True:
                buf = r.read(1 << 20)  # 1 MB chunks
                if not buf:
                    break
                f.write(buf)
        os.replace(tmp, dest)

    def _resolve_image_filenames(self) -> List[str]:
        """Read stimulus-metadata.tsv and return the sorted unique
        image filenames for this split (matches assembly row order)."""
        path = self._ensure_metadata()
        df = pd.read_csv(path)
        sub = df.loc[df["trial_type"] == self.SPLIT, "stimulus"]
        return sorted(sub.unique().tolist())

    def _resolve_path(self, image_filename: str) -> str:
        # `dog_12s.jpg` → `<root>/things_images/object_images/dog/dog_12s.jpg`
        concept = image_filename.rsplit("_", 1)[0]
        return os.path.join(
            self._image_dir, "object_images", concept, image_filename)

    # ----- lazy bootstrap -----
    def _bootstrap(self) -> None:
        if self._image_dir is None:
            self._image_dir = self._ensure_things_images()
        if self._image_filenames is None:
            self._image_filenames = self._resolve_image_filenames()
            missing = [fn for fn in self._image_filenames
                       if not os.path.exists(self._resolve_path(fn))]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} {self.SPLIT} stimuli missing from "
                    f"image cache; first 3: {missing[:3]}. "
                    f"Try overwrite=True to re-download.")

    # ----- public API -----
    def __len__(self) -> int:
        self._bootstrap()
        return len(self._image_filenames)

    def __getitem__(self, idx):
        from PIL import Image
        self._bootstrap()
        path = self._resolve_path(self._image_filenames[idx])
        return self.preprocess(Image.open(path).convert("RGB"))


class THINGSfMRIStimulusSetTrain(THINGSfMRIStimulusSet):
    """8 640 unique training images (alphabetic order)."""
    SPLIT = "train"


class THINGSfMRIStimulusSetTest(THINGSfMRIStimulusSet):
    """100 unique test images (alphabetic order). Each subject sees
    each test image 12 times during scanning; the assembly averages
    across reps so a single image-aligned response is returned."""
    SPLIT = "test"


# ---------------------------------------------------------------------------
# Helpers — OpenNeuro fetch
# ---------------------------------------------------------------------------

def _openneuro_url(subject: str, kind: str) -> str:
    """kind ∈ {'h5', 'voxel-tsv', 'stim-tsv'}."""
    base = f"{_OPENNEURO_PREFIX}/{subject}/voxel-metadata"
    if kind == "h5":
        return f"{base}/{subject}_task-things_voxel-wise-responses.h5"
    if kind == "voxel-tsv":
        return f"{base}/{subject}_task-things_voxel-metadata.tsv"
    if kind == "stim-tsv":
        return f"{base}/{subject}_task-things_stimulus-metadata.tsv"
    raise ValueError(f"unknown kind {kind!r}")


def _local_path(root_dir: str, subject: str, kind: str) -> str:
    suffix = {"h5": ".h5",
              "voxel-tsv": "_voxel-metadata.tsv",
              "stim-tsv": "_stimulus-metadata.tsv"}[kind]
    if kind == "h5":
        fname = f"{subject}_task-things_voxel-wise-responses.h5"
    elif kind == "voxel-tsv":
        fname = f"{subject}_task-things_voxel-metadata.tsv"
    else:
        fname = f"{subject}_task-things_stimulus-metadata.tsv"
    return os.path.join(root_dir, subject, fname)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

class THINGSfMRIAssembly(BaseDataset):
    """Single-trial betas + per-voxel metadata, cross-subject voxel concat.

    Args:
        root_dir: cache directory (defaults to ``SCIKIT_LEARN_DATA``).
        subjects: which of sub-01/02/03 to include (default: all 3).
        nc_testset_floor: keep voxels with ``nc_testset > X`` (% EV).
            Default 20 — comparable to NSD's per-voxel filter and
            Algonauts's retention philosophy.
        region_filter: optional ``(column, allowed_values)`` to subset
            after the NCSNR floor (e.g. ``('V1', [1])``).
        split: 'train' (8 640 unique stimuli, single-trial betas, sorted
            by stimulus filename to align across subjects), 'test'
            (100 test stimuli, averaged across 12 reps per subject), or
            'all' (concat).

    After ``get_assembly()`` is called the assembly exposes:
        ``self.voxel_table``       — concatenated voxel-metadata for kept voxels (with 'subject' col)
        ``self.image_filenames``   — list of stimulus filenames in target row order
        ``self.subject_voxel_offsets`` — cumulative kept-voxel offsets per subject
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        subjects: List[str] = THINGS_SUBJECTS,
        nc_testset_floor: float = DEFAULT_NC_TESTSET_FLOOR,
        region_filter: Optional[Tuple[str, List]] = None,
        split: str = "train",
        overwrite: bool = False,
    ):
        super().__init__(root_dir)
        self.subjects = list(subjects)
        self.nc_testset_floor = float(nc_testset_floor)
        self.region_filter = region_filter
        self.split = split
        self.overwrite = overwrite
        if split not in ("train", "test", "all"):
            raise ValueError(
                f"split must be 'train'|'test'|'all'; got {split!r}")
        self.voxel_table: Optional[pd.DataFrame] = None
        self.image_filenames: Optional[List[str]] = None
        self.subject_voxel_offsets: Optional[List[int]] = None

    def __len__(self):
        raise NotImplementedError("Use get_assembly() instead.")

    def __getitem__(self, idx):
        raise NotImplementedError("Use get_assembly() instead.")

    # ----- shared cache root (matches StimulusSet's so the 5 GB image
    # cache and 45 GB H5 cache are reused across classes) -----
    @staticmethod
    def _shared_cache_root() -> str:
        from sklearn.datasets import get_data_home
        return os.path.join(get_data_home(), "THINGSfMRI")

    @staticmethod
    def _http_download(url: str, dest: str) -> None:
        import urllib.request
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        with urllib.request.urlopen(url, timeout=60) as r, \
                open(tmp, "wb") as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
        os.replace(tmp, dest)

    # ----- fetch -----
    def _ensure_files(self, subject: str) -> Tuple[str, str, str]:
        shared = self._shared_cache_root()
        d = os.path.join(shared, subject)
        os.makedirs(d, exist_ok=True)
        paths = {}
        for kind in ("h5", "voxel-tsv", "stim-tsv"):
            local = _local_path(shared, subject, kind)
            if not os.path.exists(local) or self.overwrite:
                url = _openneuro_url(subject, kind)
                print(f"[THINGS-fMRI] fetching {url} → {local}")
                self._http_download(url, local)
            paths[kind] = local
        return paths["h5"], paths["voxel-tsv"], paths["stim-tsv"]

    # ----- per-subject load + filter -----
    def _per_subject(self, subject: str
                     ) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
        """Returns (betas_aligned, vtable_kept, image_filenames).

        betas_aligned shape:
            train: (8 640, V_kept)
            test:  (100,   V_kept)   averaged across the 12 reps
            all:   (8 740, V_kept)   train rows then averaged-test rows
        vtable_kept: voxel-metadata DataFrame, len = V_kept.
        image_filenames: row-aligned with betas_aligned.
        """
        h5_path, vtsv_path, stsv_path = self._ensure_files(subject)
        vtable = pd.read_csv(vtsv_path)
        stim = pd.read_csv(stsv_path)

        # Validate
        if "nc_testset" not in vtable.columns:
            raise RuntimeError(
                f"{vtsv_path}: no 'nc_testset' column — got "
                f"{list(vtable.columns)[:10]}")
        if "trial_type" not in stim.columns or \
                "stimulus" not in stim.columns or \
                "trial_id" not in stim.columns:
            raise RuntimeError(
                f"{stsv_path}: missing expected stimulus columns")

        # Voxel filter — start with NCSNR floor, then optional region
        keep = vtable["nc_testset"].values > self.nc_testset_floor
        if self.region_filter is not None:
            col, allowed = self.region_filter
            if col not in vtable.columns:
                raise KeyError(
                    f"region_filter col '{col}' not in voxel table; "
                    f"first 30 cols: {list(vtable.columns)[:30]}")
            keep &= vtable[col].isin(allowed).values
        if not keep.any():
            raise ValueError(
                f"[{subject}] filter (nc_testset>{self.nc_testset_floor}, "
                f"region={self.region_filter}) keeps 0 voxels")
        kept_idx = np.flatnonzero(keep)
        vtable_kept = vtable.iloc[kept_idx].reset_index(drop=True)
        print(f"[{subject}] kept {len(vtable_kept):,} / {len(vtable):,} "
              f"voxels at nc_testset > {self.nc_testset_floor}")

        # Load betas from H5 — discover the dataset name and trial axis
        with h5py.File(h5_path, "r") as h5:
            ds_name = _largest_dataset(h5)
            ds = h5[ds_name]
            # The H5 contains betas indexed by trial_id (0..9839) on one
            # axis and voxel_id on the other. Match shape against
            # the metadata to figure out orientation.
            shp = ds.shape
            n_trials = len(stim)
            n_voxels = len(vtable)
            if shp == (n_trials, n_voxels):
                trial_axis = 0
            elif shp == (n_voxels, n_trials):
                trial_axis = 1
            else:
                raise RuntimeError(
                    f"unexpected H5 shape {shp}; expected "
                    f"({n_trials},{n_voxels}) or "
                    f"({n_voxels},{n_trials})")

            # Determine row indices per split
            if self.split == "train":
                rows_mask = stim["trial_type"].values == "train"
            elif self.split == "test":
                rows_mask = stim["trial_type"].values == "test"
            else:
                rows_mask = np.ones(n_trials, dtype=bool)
            row_ids = stim.loc[rows_mask, "trial_id"].values.astype(int)
            row_stims = stim.loc[rows_mask, "stimulus"].values

            # Read the rows (h5py supports fancy indexing on one axis)
            if trial_axis == 0:
                betas = ds[row_ids, :][:, kept_idx].astype(np.float32)
            else:
                betas = ds[kept_idx, :][:, row_ids].astype(np.float32).T

        # Align rows by stimulus name so cross-subject concat works
        if self.split == "train":
            order = np.argsort(row_stims, kind="stable")
            betas_aligned = betas[order]
            stims_aligned = row_stims[order].tolist()
        elif self.split == "test":
            df = pd.DataFrame(
                {"stim": row_stims, "row": np.arange(len(row_stims))})
            grouped = df.groupby("stim", sort=True)
            uniq = list(grouped.groups.keys())
            avg = np.empty((len(uniq), betas.shape[1]), dtype=np.float32)
            for i, fn in enumerate(uniq):
                avg[i] = betas[grouped.groups[fn].values].mean(axis=0)
            betas_aligned = avg
            stims_aligned = uniq
        else:  # all
            tt = stim.loc[rows_mask, "trial_type"].values
            train_mask = tt == "train"
            test_mask = tt == "test"
            train_b = betas[train_mask]
            train_s = row_stims[train_mask]
            train_o = np.argsort(train_s, kind="stable")
            train_b = train_b[train_o]
            train_s_sorted = train_s[train_o].tolist()
            test_b = betas[test_mask]
            test_s = row_stims[test_mask]
            tdf = pd.DataFrame(
                {"stim": test_s, "row": np.arange(len(test_s))})
            tg = tdf.groupby("stim", sort=True)
            test_uniq = list(tg.groups.keys())
            test_avg = np.empty(
                (len(test_uniq), test_b.shape[1]), dtype=np.float32)
            for i, fn in enumerate(test_uniq):
                test_avg[i] = test_b[tg.groups[fn].values].mean(axis=0)
            betas_aligned = np.concatenate([train_b, test_avg], axis=0)
            stims_aligned = train_s_sorted + test_uniq

        return betas_aligned, vtable_kept, stims_aligned

    # ----- public API -----
    def get_assembly(
        self, subjects: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return ``(target, ceiling, stratify)``.

        * ``target``   : (T, V_concat) float32. T = 8 640 / 100 / 8 740.
        * ``ceiling``  : (V_concat,) float32 — per-voxel noise-ceiling
                         % EV (``nc_singletrial`` for train/all,
                         ``nc_testset`` for test).
        * ``stratify`` : None (no stratification at this layer).

        Side-effects (set on self):
            voxel_table, image_filenames, subject_voxel_offsets
        """
        subs = subjects or self.subjects
        per: List[Tuple[np.ndarray, pd.DataFrame, List[str]]] = []
        for s in subs:
            per.append(self._per_subject(s))

        # Ensure all subjects produce the same stimulus list (same stims
        # were shown to everyone)
        ref = per[0][2]
        for i, (_, _, sl) in enumerate(per[1:], start=1):
            if sl != ref:
                miss = set(ref) ^ set(sl)
                raise RuntimeError(
                    f"{subs[i]} stimulus list differs from {subs[0]}; "
                    f"{len(miss)} mismatches")

        target = np.concatenate([b for b, _, _ in per], axis=1)

        # Ceiling is published as % explainable variance (0-100) for
        # the scored target: the test-set repeat mean or single trials.
        # BBScore ceilings are reliabilities (the bound on R^2), so it
        # is EV / 100; metrics convert it per score kind
        # (metrics.utils.ceiling_for).
        ceiling_col = ("nc_testset" if self.split == "test"
                       else "nc_singletrial")
        ceiling_pct = np.concatenate(
            [vt[ceiling_col].values.astype(np.float32) for _, vt, _ in per])
        ceiling = (np.clip(ceiling_pct, 0.0, 100.0) / 100.0).astype(
            np.float32)

        offsets = [0]
        for b, _, _ in per:
            offsets.append(offsets[-1] + b.shape[1])
        self.subject_voxel_offsets = offsets

        vtables = []
        for s, (_, vt, _) in zip(subs, per):
            vt = vt.copy()
            vt["subject"] = s
            vtables.append(vt)
        self.voxel_table = pd.concat(vtables, ignore_index=True)
        self.image_filenames = ref
        return target, ceiling, None


# ---------------------------------------------------------------------------
# Helper: discover the H5's primary dataset
# ---------------------------------------------------------------------------

def _largest_dataset(h5: h5py.File) -> str:
    """Walk the H5 and return the path of the largest 2-D float dataset."""
    best: Tuple[int, str] = (-1, "")

    def visit(name, obj):
        nonlocal best
        if isinstance(obj, h5py.Dataset) and obj.ndim == 2 \
                and obj.dtype.kind == "f":
            n = obj.size
            if n > best[0]:
                best = (n, name)
    h5.visititems(visit)
    if best[0] < 0:
        raise RuntimeError("no 2-D float dataset found in H5")
    return best[1]
