"""Feature extraction wrapper.

Two allocation paths for the per-layer feature arrays:

* Default: in-RAM ``np.zeros``. Identical to the upstream behavior.
* Opt-in (``BBS_FEATURE_USE_MEMMAP=1``): ephemeral on-disk memmap under
  ``$SCIKIT_LEARN_DATA``, with two RSS-control mechanisms layered on top:

    1. Per-layer cap (``BBS_FEATURE_MEMMAP_CAP_GB``, default 600). Layers
       whose ``(N, T, D_full)`` array exceeds the cap have their non-temporal
       axes flattened and a deterministic random ``D_keep`` subset of
       columns is kept. Sub-cap layers are unchanged. The same ``(model,
       layer)`` always picks the same indices (FNV-1a seed × ``BBS_FEATURE_SUBSAMPLE_SEED``),
       so train and test extractions land on the same columns.

    2. Periodic ``mmap.madvise(MADV_DONTNEED)`` to release resident pages
       back to the kernel — without this, sequential writes to a 100+ GB
       memmap grow RSS to match the bytes written.

The memmap path is unused by the standard benchmarks; keeping it off by
default avoids surprising RSS / disk usage in unrelated runs.
"""
import atexit
import mmap
import os
import shutil
import tempfile
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.utils import custom_collate


# ── Memmap configuration (read once at import) ─────────────────────────


def _memmap_enabled() -> bool:
    return os.environ.get("BBS_FEATURE_USE_MEMMAP", "0") == "1"


_MEMMAP_CAP_GB = float(os.environ.get("BBS_FEATURE_MEMMAP_CAP_GB", "600"))
_SUBSAMPLE_SEED = int(os.environ.get("BBS_FEATURE_SUBSAMPLE_SEED", "0"))
_FLUSH_EVERY = max(1, int(os.environ.get("BBS_MEMMAP_FLUSH_EVERY", "16")))
_MEMMAP_SAFETY_FACTOR = 1.2

# Compute dtype for the autocast forward pass. float16's largest finite value is
# 65504; a model whose activations exceed that saturates to Inf mid-network and
# the next normalisation layer averages over the Inf, producing NaN features.
# bfloat16 has float32's exponent range, so it cannot overflow this way, and
# "off" runs the forward in full float32.
_AUTOCAST_DTYPES = {
    "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
}
_AUTOCAST_OFF = {"off", "0", "no", "none", "false", "fp32", "float32"}


def _autocast_setting():
    """(enabled, dtype) for the forward pass, from BBS_AUTOCAST_DTYPE."""
    mode = os.environ.get("BBS_AUTOCAST_DTYPE", "fp16").strip().lower()
    if mode in _AUTOCAST_OFF:
        return False, torch.float32
    return True, _AUTOCAST_DTYPES.get(mode, torch.float16)


def _tensor_to_numpy(t):
    """numpy has no bfloat16, so widen it; every other dtype is passed through."""
    if isinstance(t, torch.Tensor):
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.cpu().numpy()
    return t


# ── Memmap helpers ────────────────────────────────────────────────────


def _memmap_dir() -> str:
    """Directory used for ephemeral feature memmaps."""
    explicit = os.environ.get("SCIKIT_LEARN_DATA")
    if explicit:
        return explicit
    return tempfile.gettempdir()


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _alloc_memmap(shape, dtype=np.float32) -> np.memmap:
    """Allocate an ephemeral memmap that is unlinked at process exit."""
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    size_gb = nbytes / (1024 ** 3)

    tmp_dir = _memmap_dir()
    os.makedirs(tmp_dir, exist_ok=True)
    free_bytes = shutil.disk_usage(tmp_dir).free
    required_bytes = int(nbytes * _MEMMAP_SAFETY_FACTOR)
    if free_bytes < required_bytes:
        raise RuntimeError(
            f"Not enough free disk at {tmp_dir} to memmap feature array of "
            f"{size_gb:.1f} GB (need {required_bytes / (1024 ** 3):.1f} GB "
            f"with {_MEMMAP_SAFETY_FACTOR}x safety, "
            f"only {free_bytes / (1024 ** 3):.1f} GB free). "
            "Point SCIKIT_LEARN_DATA at a larger filesystem or unset "
            "BBS_FEATURE_USE_MEMMAP."
        )

    fd, path = tempfile.mkstemp(prefix="bbs_feat_", suffix=".dat", dir=tmp_dir)
    os.close(fd)
    atexit.register(_safe_unlink, path)
    print(
        f"[alloc] memmap {size_gb:.1f} GB feature array -> {path} "
        f"(free before: {free_bytes / (1024 ** 3):.1f} GB at {tmp_dir})",
        flush=True,
    )
    return np.memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))


def _drop_page_cache(arr) -> None:
    # madvise(MADV_DONTNEED) on the mmap region drops resident pages
    # (load-bearing for RSS); fadvise drops any remaining clean pages
    # held outside the mmap. Flush first so dirty pages become clean.
    if not isinstance(arr, np.memmap):
        return
    try:
        arr.flush()
    except (OSError, ValueError):
        return

    underlying = getattr(arr, "_mmap", None)
    if underlying is not None and hasattr(underlying, "madvise"):
        try:
            underlying.madvise(mmap.MADV_DONTNEED)
        except (OSError, ValueError, AttributeError):
            pass

    path = getattr(arr, "filename", None)
    if path and hasattr(os, "posix_fadvise"):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


# ── Per-layer subsample plan ──────────────────────────────────────────


class _SubsamplePlan:
    """Per-layer feature shape + column-subsample state.

    A plan is computed when a layer is first allocated and reused on
    subsequent ``extract_features`` calls (test set inherits the train
    plan), guaranteeing train/test land on the same column subset.
    """
    __slots__ = ("out_shape", "D_full", "D_keep", "idx")

    def __init__(self, out_shape, D_full, D_keep, idx):
        self.out_shape = out_shape
        self.D_full = D_full
        self.D_keep = D_keep
        self.idx = idx

    @property
    def subsamples(self) -> bool:
        return self.D_keep < self.D_full


def _stable_layer_seed(base_seed: int, key: str) -> int:
    # FNV-1a — Python's hash() is salted per-interpreter; we need the
    # same key to map to the same seed across processes and nodes.
    h = 0xCBF29CE484222325
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return ((base_seed & 0xFFFFFFFF) ^ (h & 0xFFFFFFFF)) & 0x7FFFFFFF


def _plan_subsample(N: int, per_sample_shape, cap_gb: float) -> _SubsamplePlan:
    """Build a ``_SubsamplePlan`` for an ``(N, *per_sample_shape)`` memmap.

    When ``N * T * D_full * 4`` is under ``cap_gb`` the plan is a no-op:
    ``out_shape == per_sample_shape``, ``D_keep == D_full``, ``idx is None``.
    Otherwise the non-temporal axes are flattened to a single ``D_keep`` axis
    and ``idx`` holds the kept column indices.
    """
    shape = tuple(int(s) for s in per_sample_shape)
    if not shape:
        return _SubsamplePlan(shape, 1, 1, None)

    if len(shape) == 1:
        T, non_temporal = 1, shape
    else:
        T, non_temporal = shape[0], shape[1:]
    D_full = int(np.prod(non_temporal)) if non_temporal else 1
    if D_full <= 1:
        return _SubsamplePlan(shape, D_full, D_full, None)

    cap_bytes = int(cap_gb * 1e9)
    if N * T * D_full * 4 <= cap_bytes:
        return _SubsamplePlan(shape, D_full, D_full, None)

    D_keep = max(1, cap_bytes // (N * T * 4))
    if D_keep >= D_full:
        return _SubsamplePlan(shape, D_full, D_full, None)

    out_shape = (T, int(D_keep)) if T > 1 else (int(D_keep),)
    return _SubsamplePlan(out_shape, D_full, int(D_keep), None)


def _make_subsample_idx(D_full: int, D_keep: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(D_full, size=int(D_keep), replace=False)
    ).astype(np.int64)


class FeatureExtractor:
    """Main wrapper for feature extraction from models with support for sequential models."""

    def __init__(
        self,
        model=None,
        layer_name: Union[str, List[str]] = None,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        postprocess_fn=None,
        batch_size=32,
        num_workers=0,
        static=True,
        sequence_mode="all",  # Options: "last", "all", "concatenate"
        random_projection=None,  # Options: None, "sparse", "dense"
        target_dim=4096,  # Target dimensionality for random projection
        aggregation_mode="none",  # Options: "none", "concatenate", "stack"
        flat_frames=False,
        full_width=False,
    ):
        """
        Args:
            model: Pre-trained model.
            layer_name: Name of the layer(s) to extract features from. Can be str or List[str].
            device: Device to run the model on.
            postprocess_fn: A callable that postprocesses the captured features.
            sequence_mode: How to handle sequential outputs.
            random_projection: Type of random projection to apply.
            target_dim: Target dimensionality after projection.
            aggregation_mode: Determines how multiple layers are combined:
                - "none": Returns a dictionary {layer_name: features}.
                - "concatenate": Concatenates features along the feature dimension (axis -1)
                  *before* random projection. Result: (B, [T], Sum(D)).
                - "stack": Stacks features along a new dimension (axis -2).
                  Applies random projection *per layer* first to ensure uniform dimensions.
                  Result: (B, [T], L, Target_Dim).
            flat_frames: for a static model on video, flatten each frame's
                features to one row, (B, T, D), before postprocess_fn, and
                average repeated hook outputs of a frame, as
                OnlineFeatureExtractor does. Off by default.
            full_width: raise instead of keeping a random subset of feature
                columns when memmapped features would pass
                BBS_FEATURE_MEMMAP_CAP_GB. Off by default.
        """
        self.device = device
        self.flat_frames = flat_frames
        self.full_width = full_width
        self.model = model
        self.static = static
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sequence_mode = sequence_mode

        # Handle single vs multiple layers
        if isinstance(layer_name, str):
            self.layer_names = [layer_name]
        elif isinstance(layer_name, list):
            self.layer_names = layer_name
        else:
            raise ValueError(
                "layer_name must be a string or a list of strings")

        self.aggregation_mode = aggregation_mode
        if self.aggregation_mode not in ["none", "concatenate", "stack"]:
            raise ValueError(
                f"Unknown aggregation_mode: {aggregation_mode}. Must be 'none', 'concatenate', or 'stack'.")

        # Random projection settings
        self.random_projection = random_projection
        self.target_dim = target_dim
        self.projection_matrices = {}  # Storage for RP matrices

        # Memmap-only state. Empty on the in-RAM path.
        self._use_memmap = _memmap_enabled()
        self._memmap_cap_gb = _MEMMAP_CAP_GB
        self._subsample_seed = _SUBSAMPLE_SEED
        self._plans: dict = {}

        if random_projection is not None and target_dim is None:
            raise ValueError(
                "target_dim must be specified when using random projection")

        if random_projection not in [None, "sparse", "dense"]:
            raise ValueError(
                f"random_projection must be None, 'sparse', or 'dense', got {random_projection}")

        # Validation for Stack mode (Warning only, as attributes might change post-init)
        if self.aggregation_mode == "stack" and self.random_projection is None:
            print("WARNING: aggregation_mode='stack' usually requires random_projection to ensure all layers have the same feature dimension. If layers differ in size, this will fail at runtime.")

        # Check if layers exist, auto-resolve _orig_mod prefix for torch.compile'd models
        available_layers = dict(model.named_modules())
        resolved_layer_names = []
        for l_name in self.layer_names:
            if l_name in available_layers:
                resolved_layer_names.append(l_name)
            elif f"_orig_mod.{l_name}" in available_layers:
                orig_mod_name = f"_orig_mod.{l_name}"
                print(
                    f"Layer '{l_name}' not found, using "
                    f"'{orig_mod_name}' (torch.compile wrapper).")
                resolved_layer_names.append(orig_mod_name)
            elif (l_name.startswith("_orig_mod.")
                  and l_name[len("_orig_mod."):] in available_layers):
                bare_name = l_name[len("_orig_mod."):]
                print(
                    f"Layer '{l_name}' not found, using '{bare_name}' "
                    f"(stripping _orig_mod prefix).")
                resolved_layer_names.append(bare_name)
            else:
                raise ValueError(
                    f"Layer {l_name} not found in model "
                    f"{model.__class__.__name__}. Here is \n"
                    f"Here is a list of available layers: {model}"
                )
        self.layer_names = resolved_layer_names

        self.model.eval()
        self.model.to(device)
        self.postprocess_fn = postprocess_fn

        # Storage: Dictionary mapping layer_name -> list of outputs
        self.features = {l: [] for l in self.layer_names}
        self._register_hooks()

    def _register_hooks(self):
        """Register forward hooks to capture features."""
        if self.model is None or not self.layer_names:
            return

        def get_module_by_name(model, layer_name):
            for name, module in model.named_modules():
                if name == layer_name:
                    return module
            raise ValueError(f"Layer {layer_name} not found in model")

        def hook_fn_factory(layer_id):
            """Creates a hook specific to a layer name."""
            def hook_fn(module, input, output):
                self.features[layer_id].append(output)
            return hook_fn

        for l_name in self.layer_names:
            target_layer = get_module_by_name(self.model, l_name)

            # Check if the target layer is a ModuleList
            if isinstance(target_layer, torch.nn.ModuleList):
                last_module = target_layer[-1]
                print(
                    f"WARNING: Target layer '{l_name}' is a ModuleList. Using the last module: {type(last_module).__name__}")
                last_module.register_forward_hook(hook_fn_factory(l_name))
            else:
                target_layer.register_forward_hook(hook_fn_factory(l_name))

    def _initialize_projection_matrix(self, original_dim, key):
        """Initialize the random projection matrix for a specific key.

        For sparse projections, uses actual sparse tensors for memory efficiency
        and faster matrix multiplication.
        """
        if key in self.projection_matrices:
            return

        # Use local generators to avoid affecting global random state
        # Seed based on key hash for reproducibility across different layers
        key_seed = 42 + hash(key) % (2**31)
        torch_gen = torch.Generator().manual_seed(key_seed)

        if self.random_projection == "sparse":
            # Sparse random projection using actual sparse tensors
            # Following Achlioptas (2003): s = 1/density, values in {-sqrt(s), 0, +sqrt(s)}
            density = 1.0 / np.sqrt(original_dim)
            density = min(1.0, max(0.001, density))
            s = 1.0 / density
            scale = np.sqrt(s)

            # Expected number of non-zero elements
            expected_nnz = int(original_dim * self.target_dim * density)

            # Generate sparse indices and values directly
            # Use uniform random to select which entries are non-zero
            flat_size = original_dim * self.target_dim
            nnz_mask = torch.rand(flat_size, generator=torch_gen) < density
            nnz_indices = torch.nonzero(nnz_mask, as_tuple=False).squeeze(-1)

            if nnz_indices.numel() == 0:
                # Fallback: ensure at least some entries
                nnz_indices = torch.randperm(flat_size, generator=torch_gen)[
                    :max(1, expected_nnz)]

            # Convert flat indices to 2D indices
            row_indices = nnz_indices // self.target_dim
            col_indices = nnz_indices % self.target_dim
            indices = torch.stack([row_indices, col_indices], dim=0)

            # Generate values: random signs * scale
            signs = torch.randint(0, 2, (nnz_indices.numel(),),
                                  dtype=torch.float32, generator=torch_gen) * 2 - 1
            values = signs * scale

            # Create sparse COO tensor
            projection = torch.sparse_coo_tensor(
                indices, values,
                size=(original_dim, self.target_dim),
                dtype=torch.float32
            ).coalesce()

            # Store sparse tensor
            self.projection_matrices[key] = projection.to(self.device)
            nnz_actual = projection._nnz()
            print(
                f"Initialized sparse random projection for '{key}': {original_dim} -> {self.target_dim} "
                f"(nnz={nnz_actual}, density={nnz_actual/(original_dim*self.target_dim):.4f})")

        elif self.random_projection == "dense":
            # Dense Gaussian random projection
            projection = torch.randn(
                original_dim, self.target_dim, dtype=torch.float32, generator=torch_gen)
            projection /= np.sqrt(self.target_dim)
            self.projection_matrices[key] = projection.to(self.device)
            print(
                f"Initialized dense random projection for '{key}': {original_dim} -> {self.target_dim}")

    def _apply_random_projection(self, features, key):
        """Apply random projection to features.

        Supports both dense and sparse projection matrices.
        For sparse matrices, uses efficient sparse-dense matrix multiplication.
        """
        if self.random_projection is None:
            return features

        original_shape = features.shape
        is_temporal = len(original_shape) == 3
        original_dim = original_shape[-1]

        # Check/Initialize matrix
        if key not in self.projection_matrices:
            # Skip if dim is too small, UNLESS we are stacking (need uniform dim)
            if self.target_dim >= original_dim and self.aggregation_mode != "stack":
                self.projection_matrices[key] = None  # Mark as skipped
                print(
                    f"WARNING: target_dim ({self.target_dim}) >= original_dim ({original_dim}) for '{key}'. Skipping RP.")
                return features
            self._initialize_projection_matrix(original_dim, key)

        proj_mat = self.projection_matrices[key]
        if proj_mat is None:  # Previously skipped
            return features

        if is_temporal:
            N, T, D = original_shape
            features = features.reshape(-1, D)

        # Handle sparse vs dense projection matrices
        if proj_mat.is_sparse:
            # Sparse matrix multiplication: features @ proj_mat
            # torch.sparse.mm expects (sparse, dense) -> use transpose trick
            # features @ proj_mat = (proj_mat.T @ features.T).T
            # Note: sparse.mm doesn't support half precision, so use float32
            original_dtype = features.dtype
            proj_mat_t = proj_mat.t().to(dtype=torch.float32)
            features_fp32 = features.float()
            projected = torch.sparse.mm(proj_mat_t, features_fp32.t()).t()
            projected = projected.to(dtype=original_dtype)
        else:
            # Dense matrix multiplication
            projection_matrix = proj_mat.to(dtype=features.dtype)
            projected = torch.matmul(features, projection_matrix)

        if is_temporal:
            projected = projected.reshape(N, T, self.target_dim)

        return projected

    def get_activations(self, inputs):
        """Apply optional preprocessing, move inputs to device, and pass them through the model."""
        # Clear previous features
        for l in self.layer_names:
            self.features[l] = []

        def _to_device(x):
            if torch.is_tensor(x):
                return x.to(self.device)
            if isinstance(x, dict):
                return {k: _to_device(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(_to_device(v) for v in x)
            return x

        def _flatten_5d_to_4d(x: torch.Tensor) -> torch.Tensor:
            """
            Flatten a temporal dimension into the batch for 2D conv nets.

            Supports common layouts:
              - (B, T, C, H, W) -> (B*T, C, H, W)
              - (B, C, T, H, W) -> (B*T, C, H, W)
            """
            if (not torch.is_tensor(x)) or x.ndim != 5:
                return x

            # (B, T, C, H, W)
            if x.shape[2] in (1, 3):
                return x.reshape(-1, *x.shape[2:])

            # (B, C, T, H, W)
            if x.shape[1] in (1, 3):
                b, c, t, h, w = x.shape
                return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

            # Fallback: assume (B, T, C, H, W)
            return x.reshape(-1, *x.shape[2:])

        def _is_conv2d_5d_error(err: RuntimeError) -> bool:
            msg = str(err)
            return ("conv2d" in msg) and (
                "Expected 3D (unbatched) or 4D (batched) input" in msg
                or "Expected 4D input" in msg
            )

        inputs = _to_device(inputs)

        # Proactively handle common case: static 2D models being fed (B, T, C, H, W).
        if torch.is_tensor(inputs) and inputs.ndim == 5 and self.static:
            inputs = _flatten_5d_to_4d(inputs)
        elif isinstance(inputs, dict) and self.static:
            # Some models take dict inputs (e.g. {"pixel_values": ...}).
            maybe_fixed = {}
            changed = False
            for k, v in inputs.items():
                if torch.is_tensor(v) and v.ndim == 5:
                    maybe_fixed[k] = _flatten_5d_to_4d(v)
                    changed = True
                else:
                    maybe_fixed[k] = v
            if changed:
                inputs = maybe_fixed

        device_type = torch.device(self.device).type
        want_autocast, autocast_dtype = _autocast_setting()
        autocast_enabled = device_type == "cuda" and want_autocast

        def _forward(x):
            with torch.inference_mode(), torch.amp.autocast(
                device_type, dtype=autocast_dtype, enabled=autocast_enabled
            ):
                return self.model(x)

        try:
            return _forward(inputs)
        except RuntimeError as e:
            # Defensive fallback: if a 2D conv net receives 5D input, flatten time into batch and retry.
            if torch.is_tensor(inputs) and inputs.ndim == 5 and _is_conv2d_5d_error(e):
                for l in self.layer_names:
                    self.features[l] = []
                fixed = _flatten_5d_to_4d(inputs)
                if not hasattr(self, "_warned_5d_to_4d"):
                    print(
                        "WARNING: Model raised conv2d 5D-input error; flattening temporal dim into batch for feature extraction."
                    )
                    self._warned_5d_to_4d = True
                return _forward(fixed)
            if isinstance(inputs, dict) and _is_conv2d_5d_error(e):
                fixed = {}
                changed = False
                for k, v in inputs.items():
                    if torch.is_tensor(v) and v.ndim == 5:
                        fixed[k] = _flatten_5d_to_4d(v)
                        changed = True
                    else:
                        fixed[k] = v
                if changed:
                    for l in self.layer_names:
                        self.features[l] = []
                    if not hasattr(self, "_warned_5d_to_4d"):
                        print(
                            "WARNING: Model raised conv2d 5D-input error; flattening temporal dim into batch for feature extraction."
                        )
                        self._warned_5d_to_4d = True
                    return _forward(fixed)
            raise

    @staticmethod
    def _set_weights(outputs: List[torch.Tensor], shape: Sequence[int]) -> torch.Tensor:
        """Helper to align shapes."""
        rank = len(shape)
        if rank == 5:
            return torch.cat([out[: shape[0], None, : shape[1], : shape[2], : shape[3], : shape[4]] for out in outputs], dim=1)
        elif rank == 4:
            return torch.cat([out[: shape[0], None, : shape[1], : shape[2], : shape[3]] for out in outputs], dim=1)
        elif rank == 3:
            return torch.cat([out[: shape[0], None, : shape[1], : shape[2]] for out in outputs], dim=1)
        elif rank == 2:
            return torch.cat([out[: shape[0], None, : shape[1]] for out in outputs], dim=1)
        elif rank == 1:
            return torch.cat([out[: shape[0], None] for out in outputs], dim=1)
        else:
            raise ValueError(f"Unexpected target shape rank: {shape}")

    def _process_sequence_features(self, features_list):
        if not features_list:
            return None
        processed_features = []
        for feat in features_list:
            if isinstance(feat, tuple):
                feat = feat[0]
            processed_features.append(feat)

        if self.sequence_mode == "last":
            return processed_features[-1]
        elif self.sequence_mode == "all":
            if (len(processed_features) == 1 and isinstance(processed_features[0], (list, tuple)) and all(isinstance(t, torch.Tensor) for t in processed_features[0])):
                nested = processed_features[0]
                min_shape = [min(t.shape[d] for t in nested)
                             for d in range(nested[0].ndim)]
                return self._set_weights(nested, min_shape)
            elif all(isinstance(f, torch.Tensor) for f in processed_features):
                return torch.stack(processed_features, dim=1)
            else:
                return np.array(processed_features)
        elif self.sequence_mode == "concatenate":
            if all(isinstance(f, torch.Tensor) for f in processed_features):
                flat_features = [f.flatten(1) for f in processed_features]
                return torch.cat(flat_features, dim=1)
            else:
                flat_features = [np.array(f).reshape(
                    f.shape[0], -1) for f in processed_features]
                return np.concatenate(flat_features, axis=1)
        else:
            raise ValueError(f"Unknown sequence_mode: {self.sequence_mode}")

    def _process_batch_features(self, inputs, downsample_factor, B_orig=None, T_orig=None):
        """
        Process a single batch and return features as numpy arrays.

        Returns:
            If aggregation_mode is "concatenate" or "stack":
                numpy array of shape (batch_size, ..., feature_dim)
            If aggregation_mode is "none":
                dict of {layer_name: numpy array}
        """
        B, T = B_orig, T_orig

        # 1) Handle static, temporal input reshaping
        if self.static and hasattr(inputs, 'shape') and len(inputs.shape) >= 5:
            B, T = inputs.shape[0], inputs.shape[1]
            inputs = inputs.reshape(-1, *inputs.shape[2:])

        # 2) Forward pass
        _ = self.get_activations(inputs)

        # Dictionary to hold processed numpy arrays for this batch
        batch_layer_features = {}

        # 3) Process individual layers - convert to numpy early and stay in numpy
        for l_name in self.layer_names:
            raw_list = self.features[l_name]
            if not raw_list:
                raise ValueError(f"No features captured for layer {l_name}")

            features_val = self._process_sequence_features(raw_list)

            # Convert to torch tensor if needed for GPU operations
            if not isinstance(features_val, torch.Tensor):
                features_val = torch.from_numpy(features_val)

            # Downsample (Spatial) - keep on GPU/device for efficiency
            if downsample_factor < 1.0:
                axes = list(range(1, features_val.ndim))
                max_axis = max(axes, key=lambda a: features_val.shape[a])

                key = (downsample_factor, max_axis, l_name)
                if not hasattr(self, '_pp_indices'):
                    self._pp_indices = {}

                if key not in self._pp_indices:
                    D_full = features_val.shape[max_axis]
                    D_keep = max(1, int(np.floor(D_full * downsample_factor)))
                    gen = torch.Generator(
                        device=features_val.device).manual_seed(42)
                    perm = torch.randperm(
                        D_full, device=features_val.device, generator=gen)
                    idx = perm[:D_keep]
                    idx, _ = torch.sort(idx)
                    self._pp_indices[key] = idx

                features_val = torch.index_select(
                    features_val, dim=max_axis, index=self._pp_indices[key])

            # Restore static/time shape if needed
            if self.static and B is not None and (
                    features_val.ndim > 2 or self.flat_frames):
                expected_batch = B * T
                actual_batch = features_val.shape[0]
                if actual_batch != expected_batch:
                    raise ValueError(
                        f"Shape mismatch: expected {expected_batch} (B*T={B}*{T}) samples "
                        f"but got {actual_batch}. Cannot reshape to (B, T, ...)."
                    )
                if self.flat_frames:
                    if features_val.ndim == 3 and features_val.shape[1] > 1:
                        features_val = features_val.mean(dim=1)
                    new_shape = (B, T, -1)
                else:
                    new_shape = (B, T) + features_val.shape[1:]
                features_val = features_val.reshape(new_shape)

            # Postprocess (Flatten spatial dims usually)
            if self.postprocess_fn is not None:
                features_val = self.postprocess_fn(features_val)
                if not isinstance(features_val, torch.Tensor):
                    features_val = torch.from_numpy(
                        features_val).to(self.device)

            batch_layer_features[l_name] = features_val

        # 4) Aggregation & Random Projection Logic - convert to numpy at the end
        if self.aggregation_mode == "concatenate":
            to_concat = [batch_layer_features[l] for l in self.layer_names]
            combined = torch.cat(to_concat, dim=-1)
            combined = self._apply_random_projection(combined, key="combined")
            # Convert to numpy once at the end
            return _tensor_to_numpy(combined)

        elif self.aggregation_mode == "stack":
            stack_list = []
            for l in self.layer_names:
                f = batch_layer_features[l]
                f = self._apply_random_projection(f, key=l)
                stack_list.append(f)

            try:
                combined = torch.stack(stack_list, dim=-2)
            except RuntimeError as e:
                raise RuntimeError(
                    f"Stacking failed. Layers likely have different dimensions. "
                    f"Set random_projection to 'sparse' or 'dense' to normalize dimensions. Error: {e}"
                )
            # Convert to numpy once at the end
            return _tensor_to_numpy(combined)

        else:
            # NONE (Separate) - convert each layer to numpy once
            result = {}
            for l_name in self.layer_names:
                f = batch_layer_features[l_name]
                f = self._apply_random_projection(f, key=l_name)
                result[l_name] = _tensor_to_numpy(f)
            return result

    def _warmup_get_feature_shape(self, sample_batch, downsample_factor):
        """
        Run a single batch through to determine output feature shapes.

        Returns:
            If aggregation_mode is "concatenate" or "stack":
                tuple: (sample_shape_without_batch,)  e.g. (1024,) or (T, 1024)
            If aggregation_mode is "none":
                dict: {layer_name: shape_without_batch}
        """
        if isinstance(sample_batch, (list, tuple)) and len(sample_batch) == 2:
            inputs, _ = sample_batch
        else:
            inputs = sample_batch

        result = self._process_batch_features(inputs, downsample_factor)

        if isinstance(result, dict):
            # aggregation_mode == "none"
            return {k: v.shape[1:] for k, v in result.items()}
        else:
            # aggregation_mode in ["concatenate", "stack"]
            return result.shape[1:]

    # ── Allocation + subsampling (memmap path only) ────────────────────

    def _allocate(self, key: str, per_sample_shape, total_samples: int):
        """Allocate the (N, *per_sample_shape) feature array for ``key``.

        Default path (``BBS_FEATURE_USE_MEMMAP`` unset/0): plain
        ``np.zeros``. No plan is recorded, ``_apply_subsample`` is a no-op.

        Memmap path: build or inherit the layer's ``_SubsamplePlan``, then
        allocate an ephemeral memmap of ``(N, *plan.out_shape)``.
        """
        if not self._use_memmap:
            return np.zeros((total_samples,) + tuple(per_sample_shape),
                            dtype=np.float32)

        plan = self._plans.get(key)
        if plan is None:
            plan = _plan_subsample(
                total_samples, per_sample_shape, self._memmap_cap_gb)
            if plan.subsamples and self.full_width:
                need = total_samples * np.prod(per_sample_shape) * 4 / 1e9
                raise RuntimeError(
                    f"{key}: the features need {need:.0f} GB, over "
                    f"BBS_FEATURE_MEMMAP_CAP_GB={self._memmap_cap_gb:g}, and "
                    f"this benchmark keeps every feature column. Raise "
                    f"BBS_FEATURE_MEMMAP_CAP_GB (and check the disk space).")
            if plan.subsamples:
                seed = _stable_layer_seed(self._subsample_seed, key)
                plan.idx = _make_subsample_idx(
                    plan.D_full, plan.D_keep, seed)
                T_log = plan.out_shape[0] if len(plan.out_shape) > 1 else 1
                gb = total_samples * T_log * plan.D_keep * 4 / 1e9
                print(
                    f"[subsample] {key}: D_full={plan.D_full} -> "
                    f"D_keep={plan.D_keep} ({gb:.0f} GB)", flush=True)
            self._plans[key] = plan
        elif plan.subsamples:
            print(
                f"[subsample] {key}: reusing prior plan "
                f"D_full={plan.D_full} -> D_keep={plan.D_keep}", flush=True)

        return _alloc_memmap(
            (total_samples,) + tuple(plan.out_shape), dtype=np.float32)

    def _apply_subsample(self, key: str, feats):
        """Slice ``feats`` (shape ``(B, *per_sample_shape)``) to the
        memmap's per-sample shape via the layer's stored idx.

        No-op when the plan is absent (default path) or when the layer is
        sub-cap (idx is None). Over-cap layers always have a target shape
        of ``(T, D_keep)`` (T>=1) or ``(D_keep,)`` — non-temporal axes were
        flattened by ``_plan_subsample``.
        """
        plan = self._plans.get(key)
        if plan is None or plan.idx is None:
            return feats
        B = feats.shape[0]
        if len(plan.out_shape) <= 1:
            return feats.reshape(B, -1)[:, plan.idx]
        T = plan.out_shape[0]
        return feats.reshape(B, T, -1)[:, :, plan.idx]

    def extract_features(self, dataset, downsample_factor=1.0, new_batch_size=None):
        """
        Returns:
            If aggregation_mode is "concatenate" or "stack":
                (all_features_array, all_labels)
            If aggregation_mode is "none":
                (dict_of_arrays, all_labels) where dict is {layer_name: features}
        """
        if self.model is None:
            raise ValueError("Model not loaded.")

        self.model.eval()
        batch_size = self.batch_size if new_batch_size is None else new_batch_size
        total_samples = len(dataset)

        # Create dataloader
        try:
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=custom_collate
            )
        except TypeError as e:
            raise ValueError(f"DataLoader failed: {e}")

        # Get first batch for warmup
        dataloader_iter = iter(dataloader)
        try:
            first_batch = next(dataloader_iter)
        except StopIteration:
            # Empty dataset
            if self.aggregation_mode in ["concatenate", "stack"]:
                return np.array([]).reshape(0, 0), None
            else:
                return {l: np.array([]).reshape(0, 0) for l in self.layer_names}, None

        # Warmup: determine feature shapes
        feature_shape = self._warmup_get_feature_shape(
            first_batch, downsample_factor)

        # Allocate per-key arrays. For concat/stack the single output uses
        # key "__combined__"; for "none" each layer is keyed by its name.
        # Concat/stack also returns a single array (not a dict); the
        # "none" branch returns a {layer: array} dict.
        is_combined = self.aggregation_mode in ["concatenate", "stack"]
        if is_combined:
            shapes = {"__combined__": feature_shape}
        else:
            shapes = feature_shape

        per_key_arrays = {
            key: self._allocate(key, shape, total_samples)
            for key, shape in shapes.items()
        }
        all_features = (per_key_arrays["__combined__"] if is_combined
                        else per_key_arrays)

        all_labels = []
        current_idx = 0
        batch_counter = 0

        def _evict_all():
            if not self._use_memmap:
                return
            for arr in per_key_arrays.values():
                _drop_page_cache(arr)

        def process_and_store_batch(batch):
            nonlocal current_idx, batch_counter

            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                inputs, labels = batch
            else:
                inputs, labels = batch, None

            # Process batch and get numpy arrays directly
            batch_features = self._process_batch_features(
                inputs, downsample_factor)

            # Determine batch size from the result
            if isinstance(batch_features, dict):
                first_layer = next(iter(batch_features.values()))
                batch_len = first_layer.shape[0]
            else:
                batch_len = batch_features.shape[0]

            # Store directly into pre-allocated array (no append, no copy).
            # _apply_subsample is a no-op on the in-RAM path (no plan).
            end_idx = current_idx + batch_len
            if is_combined:
                batch_features = self._apply_subsample(
                    "__combined__", batch_features)
                all_features[current_idx:end_idx] = batch_features
            else:
                for l_name, feats in batch_features.items():
                    feats = self._apply_subsample(l_name, feats)
                    all_features[l_name][current_idx:end_idx] = feats

            current_idx = end_idx

            batch_counter += 1
            if self._use_memmap and batch_counter % _FLUSH_EVERY == 0:
                _evict_all()

            # Label processing
            if labels is not None:
                def _process_labels(lbl):
                    processed = []
                    if isinstance(lbl, (list, tuple)) and len(lbl) >= 2 \
                       and hasattr(lbl[0], "__len__") and not isinstance(lbl[0], str):
                        keys = list(lbl[0])
                        arrays = []
                        for arr in lbl[1:]:
                            if torch.is_tensor(arr):
                                arr = arr.cpu().numpy()
                            if isinstance(arr, np.ndarray):
                                arr = arr.tolist()
                            elif isinstance(arr, (float, int)):
                                arr = [arr] * len(keys)
                            else:
                                arr = list(arr)
                            arrays.append(arr)
                        for tup in zip(keys, *arrays):
                            processed.append(tup)
                    else:
                        if torch.is_tensor(lbl):
                            lbl = lbl.cpu().numpy()
                        if isinstance(lbl, (float, int)):
                            processed.append(lbl)
                        elif not isinstance(lbl, (list, np.ndarray)):
                            processed.append(lbl)
                        else:
                            processed.extend(lbl)
                    return processed
                batch_labels = _process_labels(labels)
                all_labels.extend(batch_labels)

        # Process first batch (already loaded during warmup)
        process_and_store_batch(first_batch)

        # Process remaining batches
        for batch in tqdm(dataloader_iter, desc="Extracting Features", unit="batch",
                          total=len(dataloader) - 1):
            process_and_store_batch(batch)

        # Trim arrays if dataset size wasn't exact multiple of batch size
        # (shouldn't happen normally, but safety check)
        if current_idx < total_samples:
            if is_combined:
                all_features = all_features[:current_idx]
            else:
                all_features = {l: feats[:current_idx]
                                for l, feats in all_features.items()}

        # Final evict so RSS is low going into the (RAM-hungry) ridge stage
        _evict_all()

        return all_features, (all_labels if all_labels else None)
