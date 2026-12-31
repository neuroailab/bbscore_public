#!/usr/bin/env python3
"""Before-learning paper, Stage 2 photo run on the 803 zoo layers (2026-11-30; user: "lets do the photo sets only for
now. submit everything"; ImageNet: "Drop ImageNet test only"). One network per call, all of its listed layers, the
photo groups named on the command line. Runs inside focal.sif with BBScore at dfabfeb (bl_photo_job.sh).

Features: the frozen v6 recipe (vg_gram_extract_v6.py): BBScore's own model wrapper, preprocessing, hooks, sequence
handling and postprocess, called batch by batch through FeatureExtractor._process_batch_features (the function v6's
extract_features calls); full width (no column subsample, no random projection, memmap cap 1e6 GB; checked); float16
autocast first and the layer redone in bfloat16 if any of its features is not finite (TAU, dfm, dfm_lstm always
bfloat16; BL_FP32_MODELS run in float32 through bl_fp32_run.py v2, which must wrap this script). float16 features come
back from BBScore as numpy float16 and are widened to float32 (v6 stored them into a float32 array: the same values).
The TF32 state of the forward pass is the one the model load leaves (as in v6); the products set TF32 off for matmuls
(as v6's GPU gram) and the next forward pass gets the load state back.
What differs from v6, by design:
  - all listed layers of the network are hooked on one model load; each photo goes through the network once per
    "pass"; a pass reads only its own layers (the others' hook outputs are dropped every batch);
  - each layer's width is measured on one batch before the passes are planned (the zoo table's D is only a hint and
    is recorded as d_hint), and every batch must give the same width;
  - a pass keeps a set of whole layers (or one slice of a layer wider than the disk allows, cut at a multiple of
    8,192 columns) for every photo of the group in a float32 file on job-local disk, column chunk by column chunk
    (8,192 columns per chunk, v6's GPU gram chunk), so the product step reads each chunk with all its rows at once;
    chunk boundaries are v6's, so a gram is summed in v6's order;
  - batch size BL_BATCH (default 16; v6 used 4); the gate job checks this against Stage 1 (with a batch-4 arm).
Two kinds of group:
  gram groups (vtab_natural, vtab_specialized, vtab_structured, cifar10h, aircraft, fmd, cheng, things, svrt): the
    v6 gram of every row pair (each chunk centred over the group's rows in float64, cast to float32, product with TF32
    off, summed in float64; symmetrised; divided by its trace; saved float32 + v6 sidecar) in <out>/grams/<group>/.
    svrt: only the 23 problem blocks (4,000 x 4,000 each, rows in problem order, centred by the problem's own mean,
    each divided by its own trace), saved as one (23, 4000, 4000) array. things: also the raw (uncentred) gram in
    float64 products and float64 sum, symmetrised, not normalised, float64, in <out>/grams/things_raw/ (cosine
    readout); every layer's per-photo shape is in the sidecar (location-averaged arm, a later job).
  kernel groups (k_pf14, k_lamem, k_iraven, k_imnet): too many rows for a full gram, so only the columns the readout
    needs: K[all rows, readout rows] (readout rows = 45,000 train + 5,000 val; LaMem 45,000 + 3,741), each chunk
    centred by the readout rows' mean (float64), float32 products (TF32 off), float64 sum, kept as float32 (a layer
    split over passes is summed in float64 across passes, then cast). The readout is bl_sz_score.py's (functions
    copied verbatim below) at its 50k size: kernel centred on the train rows, alpha = lam x mean diagonal, 21 lams,
    one float64 Cholesky per lam, lam picked on val (ties to the larger lam), refit on train + val. Test rows are
    predicted in row chunks after the sweep (each test row is centred with the train means and its own mean, so
    chunks give the same numbers). Kept: <out>/scores/<group>/<name>.csv (+ .items.npz).
    k_imnet: rows = ImageNet readout (45,000 train + 5,000 val; the 50,000 test photos are not used) + ObjectNet +
    model-vs-human. No ImageNet test score. The fit and refit class scores (1,000 columns) of every ObjectNet and
    model-vs-human row are saved (<name>.extra.npz) for the ObjectNet and model-vs-human scorers.
A layer's output is written last (by rename) and skipped if present, so a rerun or requeue redoes only what is
missing. Per (group, precision) a timing json goes to <out>/timing/. Usage:
  bl_photo_run.py --model M --layers layers.csv --groups g1,g2 --rows_dir D --img_root D --work D --out D
  (layers.csv lines, no header: layer,d_hint,out_name)

v2 (2026-12-10; user: "if we are using a linear readout, we can use one called kernel gpu ridge that does not do
64-bit. you can launch 1-2 already run to compare results and if they match then we can run it."): features, products
and K are v1's, unchanged. Only the kernel-group readout can change, by --readout:
  f64  : v1's readout (float64 Cholesky per lam), the functions above unchanged except the device they run on
         (--ref_dev; cuda as v1, or cpu when the card cannot hold two float64 50k x 50k matrices);
  f32  : the BBScore GPUKernelRidgeCV method (metrics/gpu_kernel_ridge.py) on v1's lam grid and pick rule: blocks of K
         in float32 on the GPU, centred on the train rows as v1 (means summed in float64, subtracted in float32), one
         float32 eigh of the centred train block, eigenvalues floored at 0, w = 1 / (eigenvalue + alpha) with w = 0 on
         the eigenvector most aligned with the constant vector (BBScore's intercept step), alpha = lam x mean diagonal
         over v1's 21 lams, lam picked on val with v1's rule (ties to the larger lam), refit on train + val with one
         more eigh at the same lam. No lam can fail; the smallest raw eigenvalue and the lams at which
         (smallest raw eigenvalue + alpha) <= 0 are logged. TF32 off for every matmul.
  both : f32 writes the normal outputs; f64 writes the same files under <out>/scores_f64ref/ (comparison runs only).

v3 (2026-12-11; user: "if you are not doing that do it on one that is done already, if the results match after only
one test replace it" / "make sure things run like we do on the kernel ridge version on gpu if possible"): only the f32
eigh call changes. v2 called torch.linalg.eigh, which fails on the lab build (torch 2.9.1+cu126) at n >= 44,968
(cuSOLVER's 32-bit syevd: INVALID_VALUE at bufferSize; magma segfaults). v3 calls cupy's syevd (cupy 13.6:
cusolverDnXsyevd, the 64-bit API; the call behind BBScore's cp.linalg.eigh), on the same triangle (BBScore's UPLO='L'
on the row-major block), in place: the block's memory is overwritten with the eigenvectors, so block + solver
workspace fit one 46 GB A40 at n = 50,000. cupy allocates through torch's caching allocator (one pool; peak_gpu_gb
counts the solver workspace). Because the block is overwritten, the fit / refit residuals are computed from the
products in 8,192-row blocks (same quantity). A GPU out-of-memory error anywhere in the f32 readout frees the attempt
and restarts the readout after 120 s (cards are shared), up to 360 times. No CPU eigh fallback. Everything else is v2.

v4 (2026-12-11): adds --readout f32h. The float32 cuSOLVER eigh (cusolverDnXsyevd, cupy 13.6, lab cuSOLVER 11.7)
works up to n = 46,340 and fails above (n = 46,341 and 50,000: CUSOLVER_STATUS_INTERNAL_ERROR then an illegal
address; 46,340^2 < 2^31 < 46,341^2, so likely a 32-bit index inside the solver; also reported at n = 50,000 on CUDA
13.2). The lam search (train rows: 45,000, or 44,968 for k_lamem) fits; the refit on train + val (48,707-50,000)
does not. f32h: lam search and the fit route = the f32 readout (float32 eigh on the GPU, BBScore method, v1's lam grid
and pick rule); refit route = v1's float64 Cholesky refit (on --ref_dev) on train + val, starting at the picked lam and
stepping up while not positive definite, exactly v1's refit. f32, f64 and both are unchanged from v3.

v5 (2026-12-11 night): f32h with a per-readout fallback (--f32h_tries N > 0). The float32 eigh needs ~29 GB of the card
(measured peak 28.93 GB at 45,000 train rows); lab cards shared with other users often have less. Before each kernel
readout: empty the cache; if free + own allocated >= --f32h_need_gb (default 30), run the f32h readout (v4 code,
unchanged); on not enough room or a GPU out-of-memory error, wait OOM_WAIT_S and try again, at most N tries; then run
v1's float64 Cholesky readout (score_kernel, unchanged) on --ref_dev for this readout. The csv 'readout' column says
which one ran and why. --f32h_tries 0 = v4 behaviour (wait on out-of-memory up to OOM_TRIES).

v6 (2026-12-11 late): kernel products wait on a full card instead of failing (cz task k199 died at 20:04 when another
process took 42 GB of its card). In kernel_piece a GPU out-of-memory error inside a row group drops that group's GPU
tensors, waits OOM_WAIT_S, re-sizes the row groups from the free memory at that moment (the v5 rule) and redoes the
group from zero, at most OOM_TRIES times per piece. Safe: the CPU output is written only after a group's last chunk, so
a failed group has added nothing. The sums per row are the same products over the same chunks; only the row grouping
can change. Everything else is v5.

v7 (2026-12-12; user: "optimize this to the max while guaranteeing the same results (a very small diff is fine)"):
--budget_gb B caps each group's pass width at B x 1e9 / (that group's rows x 4 bytes), rounded down to a multiple of
CHUNK (and at the disk rule and --force_wmax as before). Until v6 the cz task script passed one width per line, set by
the line's largest set, so small sets that share a line with SVRT or I-RAVEN ran every photo through the network up to
28 times. The store never exceeds B GB, as before. Chunk boundaries inside a layer stay at multiples of CHUNK from the
layer's first column whatever the width, and the sums run over the same chunks in the same order (a split layer's
float64 sum moves to the CPU between passes and back, exactly), so grams are unchanged; kernel products already vary
in the last float32 bits with the row grouping (v5 rule). Gram lines now also run this file (their code path is v1's).
Everything else is v6.

v8 (2026-12-12; same request): the same numbers, less waiting. Measured on one LaMem pass (ResNet-101 layer3, 181 s):
the forward pass took 49 s; widening float16 features to float32 on the CPU 52 s, disk writes 45 s, the non-finite
count and buffer copies 14 s, all one after another on the main thread. Now:
  - BBScore's last step (_tensor_to_numpy, a .cpu().numpy()) is bypassed while a batch is processed, so features stay
    on the GPU; there they are flattened as numpy did (C order), widened to float32 (float16 / bfloat16 -> float32 is
    exact, as v7's numpy cast), counted for non-finite values (the same counts), cut to the pass's columns and copied
    into the row buffer; the probe batch still returns numpy (the same values);
  - a writer thread writes each full row buffer (the same bytes at the same offsets, Store.write unchanged) while the
    next one fills (two buffer sets);
  - products: chunks of the store are read one step ahead on a thread, moved to the GPU as float32 and widened to
    float64 there (v7 widened on the CPU and moved twice the bytes; the same float64 values);
  - kernel products: the readout rows' centred float32 values (Ff) are also the first nF rows of X; v8 takes those X rows
    from Ff instead of reading and centring them again (the same values: the same float64 subtraction of the same
    mean, the same cast).
Grams: the same bits as v7 for the same features. Kernel products: the same per-row-group products as v7.

v9 (2026-12-12; same request): the store keeps each layer in the type the network gave it. Under float16 or bfloat16
autocast most layers come out as 16-bit numbers; until v8 they were widened to float32 before the store (exact, twice
the bytes). Now a layer whose probe batch is float16 or bfloat16 is stored as such (2 bytes a value; bfloat16 as its
raw 16 bits) and widened to float64 on the GPU when read, as before (exact either way: the same float64 values). Any
other type is stored as float32 as before. A 16-bit layer takes half the bytes, so a pass holds twice its columns
(still multiples of CHUNK) and the disk moves half the bytes. A batch whose type differs from its layer's probe batch
stops the run. --store32 keeps v8's float32 store. Kernel products: the readout rows centred once per piece and kept
(on the card when that leaves the row groups as big, else in RAM when the node has room) instead of once per row
group (v8b; the same values; row groups may differ in size, v5 rule). Grams: the same bits as v8; a GPU out-of-memory
error in a gram step (sum allocated or moved to the card, chunk widened, product) now waits OOM_WAIT_S and redoes
that step, at most OOM_TRIES times (v8 stopped the line; a test line on a card shared with a readout died of one).
v9b (2026-12-12): the same for the pass (every photo through the network): a GPU out-of-memory error there now waits
OOM_WAIT_S and redoes the whole pass from the first photo, at most OOM_TRIES times. The pass writes the same columns
again, so the values are the same. (Task k426 lost its ImageNet line to one at the start of a pass, on a card shared
with another slot's readout.)

"""
import argparse
import faulthandler
import gc
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import queue
from concurrent.futures import ThreadPoolExecutor

faulthandler.register(signal.SIGUSR1, all_threads=True)
VERSION = 'bl_photo_run.py v9b'
BBS_ROOT = os.environ.get('BBS_ROOT', '/ccn2/u/thekej/BBScore_gdtfix_main')
sys.path.insert(0, BBS_ROOT)
os.chdir(BBS_ROOT)
os.environ['BBS_FEATURE_USE_MEMMAP'] = '1'
MEMMAP_CAP_GB = 1e6  # BBScore reads the cap once, at import of extractor_wrapper
os.environ['BBS_FEATURE_MEMMAP_CAP_GB'] = str(MEMMAP_CAP_GB)

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--layers', required=True)
ap.add_argument('--groups', required=True)
ap.add_argument('--rows_dir', required=True)
ap.add_argument('--img_root', required=True)
ap.add_argument('--work', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--disk_frac', type=float, default=0.75)
ap.add_argument('--max_rows', type=int, default=0, help='smoke test only: first rows of each split / set')
ap.add_argument('--force_wmax', type=int, default=0,
                help='gate only: at most this many columns per pass (a multiple of 8,192), to test the split path')
ap.add_argument('--budget_gb', type=float, default=0,
                help='v7: per group, at most this many GB of store per pass (width = budget / (rows x 4), a multiple of 8,192)')
ap.add_argument('--store32', action='store_true',
                help='v9: keep every layer as float32 in the store (v8), even when the network gives 16-bit features')
ap.add_argument('--keep_kernel', default='',
                help='gate only: kernel groups (comma-separated) whose readout block K[readout rows, readout rows] is also saved '
                     '(<out>/kernels/<group>/<name>.npy, float32) for a direct comparison')
ap.add_argument('--readout', choices=['f32', 'f64', 'both', 'f32h'], default='f32',
                help='kernel groups: f32 eigh readout (v2 default), v1 float64 Cholesky, both (f64 to scores_f64ref/), '
                     'or f32h (v4: f32 lam search + v1 float64 Cholesky refit on --ref_dev)')
ap.add_argument('--ref_dev', choices=['cuda', 'cpu'], default='cuda', help='device of the f64 readout')
ap.add_argument('--f32h_tries', type=int, default=0,
                help='v5, f32h only: tries before falling back to the v1 float64 readout for that readout (0 = v4: no '
                     'fallback, wait on out-of-memory)')
ap.add_argument('--f32h_need_gb', type=float, default=30.0,
                help='v5, f32h only: free + own allocated GPU memory (GB) needed to start the f32h readout')
args = ap.parse_args()

# v6 order: the work folder (BBScore's $SCIKIT_LEARN_DATA: weights/ and its memmaps) is set before BBScore is imported
os.makedirs(args.work, exist_ok=True)
for _f in os.listdir(args.work):  # a store left by a killed run of this job
    if _f.startswith('store_') and _f.endswith('.f32'):
        os.unlink(os.path.join(args.work, _f))
_w = os.path.join(args.work, 'weights')
if not os.path.lexists(_w):
    os.symlink(os.environ.get('VG_WEIGHTS', '/ccn2/u/thekej/bbscore_data/weights'), _w)
os.environ['SCIKIT_LEARN_DATA'] = args.work

CHUNK = 8192
assert args.force_wmax % CHUNK == 0, 'force_wmax must be a multiple of 8,192'
BATCH = int(os.environ.get('BL_BATCH', '16'))
NWORK = int(os.environ.get('NCPU', '8'))
WEIGHTS = os.environ.get('VG_WEIGHTS', '/ccn2/u/thekej/bbscore_data/weights')
BF16_MODELS = set(filter(None, os.environ.get('VG_BF16_MODELS', 'TAU,dfm,dfm_lstm').split(',')))
FP32_MODELS = set(filter(None, os.environ.get('BL_FP32_MODELS', '').split(',')))
GRAM_GROUPS = ['vtab_natural', 'vtab_specialized', 'vtab_structured', 'cifar10h', 'aircraft', 'fmd', 'cheng',
               'things', 'svrt']
KERNEL_GROUPS = {'k_pf14': ['pf14'], 'k_lamem': ['lamem'], 'k_iraven': ['iraven'],
                 'k_imnet': ['imnet', 'objectnet', 'mvh']}
DEV = torch.device('cuda')
RDEV = torch.device(args.ref_dev)  # device of the v1 (float64) readout
assert torch.cuda.device_count() == 1, f'expected 1 visible GPU, got {torch.cuda.device_count()}'
GPU = torch.cuda.get_device_name(0)
SCRIPT_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
JOB = os.environ.get('SLURM_JOB_ID', '')
T0 = time.time()


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}] ' + ' '.join(str(x) for x in a), flush=True)


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def bbs_commit():
    try:
        return subprocess.run(['git', '-C', BBS_ROOT, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE,
                              universal_newlines=True, timeout=30).stdout.strip()
    except Exception:
        return 'unknown'


def prec_get():
    """The matmul TF32 state (cuDNN's is never touched)."""
    return (torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32))


def prec_set(s):
    torch.set_float32_matmul_precision(s[0])
    torch.backends.cuda.matmul.allow_tf32 = s[1]


def products_prec():
    """v6 gram_gpu's setting: float32 matmul products without TF32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def save_atomic(path, fn):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        fn(fh)
    os.replace(tmp, path)


def json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


# ---------------- groups: rows in a fixed order ----------------
def read_rows(name):
    p = os.path.join(args.rows_dir, name + '_rows.csv')
    r = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert (r['row'].values.astype(int) == np.arange(len(r))).all(), p
    return r, md5(p)


def group_rows(g):
    """DataFrame of the group's rows in processing order (columns set, row, path, task, kind, label, item, split),
    the readout count nF (kernel groups; 0 for gram groups) and the rows csv md5s."""
    sets = KERNEL_GROUPS.get(g, [g])
    parts, md5s = [], {}
    for s in sets:
        r, m = read_rows(s)
        md5s[s] = m
        r = r.assign(set=s)
        for c in ('task', 'kind', 'label', 'item'):
            if c not in r.columns:
                r[c] = ''
        if s == 'svrt':  # the blocks need every row, in problem order
            assert not args.max_rows, 'svrt: no --max_rows (23 blocks of 4,000 rows)'
            assert len(r) == 92000 and (r['problem'].astype(int).values == np.repeat(np.arange(1, 24), 4000)).all()
        if g in KERNEL_GROUPS and s == sets[0]:
            sp = r['split_50k'].values
            order = [r[sp == k] for k in ('train', 'val', 'test')]
            if g == 'k_imnet':
                order = order[:2]  # ImageNet test photos: not used (user, 2026-11-30)
            if args.max_rows:
                order = [o.head(args.max_rows) if g != 'k_iraven' else o.head(8 * (args.max_rows // 8)) for o in order]
            r = pd.concat(order)
            r['split'] = np.concatenate([[k] * len(o) for k, o in zip(('train', 'val', 'test'), order)])
        else:
            if args.max_rows:
                r = r.head(args.max_rows)
            r['split'] = 'extra' if g in KERNEL_GROUPS else ''
        parts.append(r[['set', 'row', 'path', 'task', 'kind', 'label', 'item', 'split']])
    rows = pd.concat(parts, ignore_index=True)
    nF = int(rows['split'].isin(['train', 'val']).sum()) if g in KERNEL_GROUPS else 0
    if nF:
        assert rows['split'].isin(['train', 'val']).values[:nF].all()
        assert not rows['split'].isin(['train', 'val']).values[nF:].any()
    return rows, nF, md5s


# ---------------- model + extractor ----------------
from extractor_wrapper import FeatureExtractor  # noqa: E402
import extractor_wrapper as EW  # noqa: E402
from models import get_model_class_and_id  # noqa: E402
from data.LAIONfMRI import LAIONfMRIStimulusSet  # noqa: E402
from data.utils import custom_collate  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


class FileStimulusSet(LAIONfMRIStimulusSet):
    """The given photos in order (parent's preprocess / getitem), as v6."""

    def __init__(self, paths, **kw):
        self._paths = list(paths)
        super().__init__(**kw)

    def _bootstrap(self):
        if self._image_names is None:
            self._image_names = list(self._paths)

    def _load_image(self, image_name):
        from PIL import Image
        with Image.open(image_name) as im:
            im.load()
            return im.copy()


def _keep_tensor(t):
    """v8: stands in for BBScore's _tensor_to_numpy during a batch (the tensor is widened and moved by the runner)."""
    return t


class Net:
    """One model load (v6's order of calls) with every listed layer hooked; a pass reads only its own layers."""

    def __init__(self, layers, dtype):
        torch._dynamo.reset()  # a compiled model can skip the hook on a new instance
        os.environ['BBS_AUTOCAST_DTYPE'] = dtype  # fp16 / bf16; fp32 = autocast off
        self.dtype = dtype
        cls, mid = get_model_class_and_id(args.model)
        self.inst = cls()
        self.pre = self.inst.preprocess_fn  # v6 took it before get_model
        self.model = self.inst.get_model(mid)
        self.ext = FeatureExtractor(self.model, list(layers), postprocess_fn=self.inst.postprocess_fn,
                                    batch_size=BATCH, num_workers=NWORK, static=self.inst.static,
                                    aggregation_mode='none')
        self.ext.model.eval()
        self.check_shrink()
        self.resolved = dict(zip(layers, self.ext.layer_names))
        if len(set(self.resolved.values())) != len(layers):
            raise RuntimeError(f'two listed layers resolve to one module: {self.resolved}')
        self.all_names = list(self.ext.layer_names)
        on, dt = EW._autocast_setting()
        self.autocast = str(dt).replace('torch.', '') if on else 'off'
        if dtype == 'fp32':
            if not os.environ.get('BL_FP32_RUNNER'):
                raise RuntimeError(f'{args.model} is in BL_FP32_MODELS but bl_fp32_run.py v2 is not wrapping this run')
            if on:
                raise RuntimeError('float32 run but autocast is on')
            bad = [n for n, t in list(self.model.named_parameters()) + list(self.model.named_buffers())
                   if t.is_floating_point() and t.dtype != torch.float32]
            if bad:
                raise RuntimeError(f'float32 run but {len(bad)} floating tensors are not float32, e.g. {bad[:3]}')
        elif not on or self.autocast != {'fp16': 'float16', 'bf16': 'bfloat16'}[dtype]:
            raise RuntimeError(f'asked autocast {dtype}, BBScore says {self.autocast}')
        self.prec = prec_get()
        log(f'model {args.model} loaded ({dtype}), {len(layers)} layers hooked, autocast {self.autocast}, '
            f'forward matmul precision {self.prec}')

    def check_shrink(self):
        """v6's check: no column subsample, no random projection, the memmap cap as set."""
        if self.ext._memmap_cap_gb != MEMMAP_CAP_GB:
            raise RuntimeError(f'BBScore memmap cap is {self.ext._memmap_cap_gb} GB, want {MEMMAP_CAP_GB}')
        cut = {k: (p.D_full, p.D_keep) for k, p in self.ext._plans.items() if p.subsamples}
        if cut or self.ext.random_projection is not None or getattr(self.ext, '_pp_indices', None):
            raise RuntimeError(f'features would be shrunk: subsample {cut}, '
                               f'random_projection {self.ext.random_projection}')

    def batches(self, paths, layers, widths=None, dev=False, raw=False):
        """Yields (row0, {layer: (B, D) float32, flat}, {layer: per-photo shape}) for the photos, in order. v8: the
        features stay where BBScore left them (the GPU) and are flattened and widened there; dev=True yields those
        torch tensors, dev=False numpy (v7's values either way)."""
        # v9: raw=True (with dev=True) keeps each layer in the type the network gave it (flattened, not widened);
        # self.last_dts holds the types of the last batch
        prec_set(self.prec)
        self.ext.model.eval()
        stim = FileStimulusSet(paths, preprocess=self.pre)
        assert len(stim) == len(paths)
        dl = DataLoader(stim, batch_size=BATCH, shuffle=False, num_workers=NWORK, collate_fn=custom_collate)
        names = [self.resolved[l] for l in layers]
        self.last_dts = {}
        row0 = 0
        for batch in dl:
            inputs = batch[0] if isinstance(batch, (list, tuple)) and len(batch) == 2 else batch
            self.ext.layer_names = names
            to_np = EW._tensor_to_numpy
            EW._tensor_to_numpy = _keep_tensor  # v8: BBScore's last step (.cpu().numpy()) skipped
            try:
                out = self.ext._process_batch_features(inputs, 1.0)
            finally:
                EW._tensor_to_numpy = to_np
                self.ext.layer_names = self.all_names
                for k in self.ext.features:
                    self.ext.features[k] = []
            res, shp, b = {}, {}, None
            for l, n in zip(layers, names):
                x = out[n]
                if not isinstance(x, torch.Tensor):
                    x = torch.from_numpy(np.asarray(x))
                b = x.shape[0] if b is None else b
                if x.shape[0] != b:
                    raise RuntimeError(f'{l}: {x.shape[0]} photos in a batch of {b}')
                shp[l] = [int(v) for v in x.shape[1:]]
                self.last_dts[l] = x.dtype
                # v7: np.ascontiguousarray(numpy x .reshape(b, -1), float32); the same C order and exact widening
                if raw:  # v9: the same C order, the type kept
                    f = x.reshape(b, -1).contiguous()
                else:
                    f = x.reshape(b, -1).to(torch.float32).contiguous()
                if widths is not None and f.shape[1] != widths[l]:
                    raise RuntimeError(f'{l}: width {f.shape[1]} at row {row0}, {widths[l]} on the probe batch')
                res[l] = f if dev else f.cpu().numpy()
            del out
            yield row0, res, shp
            row0 += b
        assert row0 == len(paths), (row0, len(paths))
        self.check_shrink()

    def probe(self, paths, layers):
        """Widths, per-photo shapes and (v9) feature types of the layers, from the group's first batch."""
        for _, res, shp in self.batches(paths[:BATCH], layers):
            return {l: int(res[l].shape[1]) for l in layers}, shp, dict(self.last_dts)

    def close(self):
        del self.ext, self.model, self.inst, self.pre
        gc.collect()
        torch.cuda.empty_cache()


# ---------------- pass planning and the feature store ----------------
def plan_passes(todo, widths, N, work, isz=None):
    """Greedy: whole layers in order while they fit; a layer wider than a pass gets passes of its own, cut at
    multiples of CHUNK. Returns ([[(layer, c0, c1), ...], ...], wmax, free bytes). v9: isz = bytes per stored value
    per layer (4, or 2 for a 16-bit layer); wmax stays in float32 columns (v8's rule, the same bytes), and a 16-bit
    layer costs half a column per column, so it gets 4 / isz times the columns (a multiple of CHUNK)."""
    isz = isz or {}
    st = os.statvfs(work)
    free = st.f_bavail * st.f_frsize
    wmax = int(args.disk_frac * free / (N * 4)) // CHUNK * CHUNK
    if args.force_wmax:
        wmax = min(wmax, args.force_wmax)
    if args.budget_gb:  # v7: per group, from its own rows
        wmax = min(wmax, int(args.budget_gb * 1e9 / (N * 4)) // CHUNK * CHUNK)
    if wmax < CHUNK:
        raise RuntimeError(f'job-local disk too small: {free / 1e9:.0f} GB free for {N} rows')
    passes, cur, w = [], [], 0
    for l in todo:
        D, s = widths[l], isz.get(l, 4)
        wl = wmax * 4 // s
        if D > wl:
            if cur:
                passes.append(cur)
                cur, w = [], 0
            for c0 in range(0, D, wl):
                passes.append([(l, c0, min(D, c0 + wl))])
            continue
        if w + D * s > wmax * 4:  # w in bytes per row
            passes.append(cur)
            cur, w = [], 0
        cur.append((l, 0, D))
        w += D * s
    if cur:
        passes.append(cur)
    return passes, wmax, free


NP_OF = {torch.float16: np.float16, torch.bfloat16: np.int16, torch.float32: np.float32}  # v9: bfloat16 as raw bits


class Store:
    """File: piece after piece, inside a piece chunk after chunk (CHUNK columns, the last may be narrower), inside a
    chunk row after row. Chunk j (first column j of the piece) starts at base + N * j * isz. v9: each piece is kept
    in its layer's store type (float32, or float16 / bfloat16 for 16-bit layers; isz 4 or 2 bytes); read returns a
    CPU torch tensor of that type."""

    def __init__(self, path, pieces, N, sdt=None):
        self.path, self.N = path, N
        sdt = sdt or {}
        self.sdt = {p: sdt.get(p[0], torch.float32) for p in pieces}
        self.isz = {p: int(np.dtype(NP_OF[self.sdt[p]]).itemsize) for p in pieces}
        self.base, off = {}, 0
        for p in pieces:
            self.base[p] = off
            off += N * (p[2] - p[1]) * self.isz[p]
        self.size = off
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(self.fd, off)

    def chunks(self, p):
        w = p[2] - p[1]
        return [(j, min(CHUNK, w - j)) for j in range(0, w, CHUNK)]

    def write(self, p, row0, X):
        """X: (n, piece width) numpy of the piece's store type = rows row0 .. row0 + n - 1 of piece p."""
        assert X.dtype == NP_OF[self.sdt[p]], (X.dtype, self.sdt[p])
        for j, cw in self.chunks(p):
            buf = np.ascontiguousarray(X[:, j:j + cw])
            mv = memoryview(buf).cast('B')
            off = self.base[p] + (self.N * j + row0 * cw) * self.isz[p]
            done = 0
            while done < len(mv):
                k = os.pwrite(self.fd, mv[done:], off + done)
                if k <= 0:
                    raise OSError(f'short write at {off + done}')
                done += k

    def read(self, p, j, cw, r0, r1):
        out = np.empty((r1 - r0, cw), dtype=NP_OF[self.sdt[p]])
        mv = memoryview(out).cast('B')
        off = self.base[p] + (self.N * j + r0 * cw) * self.isz[p]
        got = 0
        while got < len(mv):
            k = os.preadv(self.fd, [mv[got:]], off + got)
            if k <= 0:
                raise OSError(f'short read at {off + got}')
            got += k
        t = torch.from_numpy(out)
        return t.view(torch.bfloat16) if self.sdt[p] == torch.bfloat16 else t

    def close(self):
        os.close(self.fd)
        os.unlink(self.path)


def run_pass(net, paths, pieces, store, widths):
    """Every photo through the network once; each piece's columns go to the store; non-finite values are counted
    per layer (inside the pieces of this pass)."""
    layers = list(dict.fromkeys(p[0] for p in pieces))
    width = sum(p[2] - p[1] for p in pieces)
    row_bytes = sum((p[2] - p[1]) * store.isz[p] for p in pieces)  # v9: each piece in its store type
    rbuf = max(BATCH, min(4096, int(4e9 // row_bytes) // BATCH * BATCH))
    # v8: two buffer sets; the writer thread writes a full set (v7's Store.write calls, in v7's order) while the
    # next fills; non-finite values are counted on the GPU
    sets = [{p: np.empty((rbuf, p[2] - p[1]), dtype=NP_OF[store.sdt[p]]) for p in pieces} for _ in range(2)]
    bad = {l: None for l in layers}
    todo, free, err = queue.Queue(), queue.Queue(), []
    for k in range(2):
        free.put(k)

    def writer():
        while True:
            item = todo.get()
            if item is None:
                return
            k, s0, n = item
            try:
                if not err:
                    for q in pieces:
                        store.write(q, s0, sets[k][q][:n])
            except BaseException as e:  # noqa: BLE001 (raised on the main thread)
                err.append(e)
            finally:
                free.put(k)

    def check():
        if err:
            raise RuntimeError(f'store writer failed: {err[0]!r}') from err[0]

    th = threading.Thread(target=writer, name='store-writer', daemon=True)
    th.start()
    n_in, start, nrow, waited = 0, 0, 0, 0.0
    t = tlog = time.time()
    try:
        cur = free.get()
        for row0, feats, _ in net.batches(paths, layers, widths, dev=True, raw=True):
            check()
            b = next(iter(feats.values())).shape[0]
            if n_in + b > rbuf:
                todo.put((cur, start, n_in))
                t1 = time.time()
                cur = free.get()
                waited += time.time() - t1
                check()
                start, n_in = row0, 0
            assert start + n_in == row0
            for p in pieces:
                x = feats[p[0]][:, p[1]:p[2]]
                want = store.sdt[p]
                if x.dtype != want:  # v9: a 16-bit store takes only its own type; float32 takes any (v8: widened)
                    if want != torch.float32:
                        raise RuntimeError(f'{p[0]}: {x.dtype} features at row {row0}, the store keeps {want}')
                    x = x.to(torch.float32)
                c = torch.count_nonzero(~torch.isfinite(x))
                bad[p[0]] = c if bad[p[0]] is None else bad[p[0]] + c
                dst = torch.from_numpy(sets[cur][p][n_in:n_in + b])
                (dst.view(torch.bfloat16) if want == torch.bfloat16 else dst).copy_(x)
            feats = x = None
            n_in += b
            nrow = row0 + b
            if time.time() - tlog > 600:
                log(f'  rows {nrow}/{len(paths)} {time.time() - t:.0f}s (waited {waited:.0f}s for the disk)')
                tlog = time.time()
        if n_in:
            todo.put((cur, start, n_in))
    finally:
        todo.put(None)
        t1 = time.time()
        th.join()
        waited += time.time() - t1
    check()
    assert nrow == len(paths), (nrow, len(paths))
    del sets
    bad = {l: 0 if v is None else int(v.item()) for l, v in bad.items()}
    secs = time.time() - t
    log(f'  pass: {len(paths)} photos, {width} columns ({len(layers)} layers), {secs:.0f}s '
        f'(waited {waited:.0f}s for the disk)')
    return bad, secs


# ---------------- products ----------------
def gpu_free():
    torch.cuda.empty_cache()
    f, _ = torch.cuda.mem_get_info()
    return f


def read_ahead(store, reqs):
    """v8: store.read(*r) for r in reqs, in order, the next one read on a thread while the caller works (same bytes)."""
    reqs = list(reqs)
    with ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(store.read, *r) for r in reqs[:2]]
        for i in range(len(reqs)):
            a = futs[i].result()
            futs[i] = None
            if i + 2 < len(reqs):
                futs.append(ex.submit(store.read, *reqs[i + 2]))
            yield a
            del a


def to_dev64(a):
    """v8: float32 numpy -> float64 tensor on the GPU, moved as float32 and widened there in row blocks (v7's
    .to(DEV, float64) widened on the CPU and moved twice the bytes; float32 -> float64 is exact either way)."""
    # v9: a may also be a CPU tensor of float16 / bfloat16 (the 16-bit store), moved as is and widened on the GPU (exact)
    if isinstance(a, np.ndarray):
        a = torch.from_numpy(a)
    out = torch.empty(tuple(a.shape), dtype=torch.float64, device=DEV)
    for s in range(0, a.shape[0], 16384):
        out[s:s + 16384].copy_(a[s:s + 16384].to(DEV))
    return out


def gram_piece(store, p, G, mode, nblk=0):
    """Add the piece's columns to G (float64, GPU): 'full' (v6: chunk centred in float64, float32 product, float64
    sum), 'svrt' (the same per diagonal block, centred by the block's own mean), 'raw' (things: float64, uncentred).
    v8: reads one chunk ahead; widened on the GPU (the same float64 values)."""
    products_prec()
    N = store.N
    rd = read_ahead(store, [(p, j, cw, 0, N) for j, cw in store.chunks(p)])
    try:
        _gram_chunks(store, p, G, mode, nblk, rd)
    finally:
        rd.close()


def _gram_chunks(store, p, G, mode, nblk, rd):
    N = store.N
    for j, cw in store.chunks(p):
        a = next(rd)
        if mode == 'raw':
            B = oom_retry(lambda: to_dev64(a), 'gram chunk')
            G.addmm_(B, B.T)  # as v8 (float64; no new card memory)
        elif mode == 'full':
            def cen():
                B = to_dev64(a)
                B -= B.mean(dim=0, keepdim=True)
                return B.float()
            Bf = oom_retry(cen, 'gram chunk')
            P = oom_retry(lambda: torch.mm(Bf, Bf.T), 'gram product')
            del Bf
            G += P
            del P
            continue
        else:
            s = N // nblk
            B = oom_retry(lambda: to_dev64(a), 'gram chunk')
            for k in range(nblk):
                Bk = B[k * s:(k + 1) * s]
                Bf = oom_retry(lambda: (Bk - Bk.mean(dim=0, keepdim=True)).float(), 'gram block')
                P = oom_retry(lambda: torch.mm(Bf, Bf.T), 'gram product')
                del Bf, Bk
                G[k] += P
                del P
        del B, a


def oom_retry(fn, what):
    """v9: fn() again after OOM_WAIT_S on a GPU out-of-memory error (cards are shared), at most OOM_TRIES times. Only
    used on steps that change nothing before they finish, so a retry gives the same values."""
    for k in range(OOM_TRIES):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 (re-raised unless out of memory)
            if not is_oom(e) or k + 1 == OOM_TRIES:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            log(f'  {what}: GPU out of memory ({torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free), try {k + 1}; '
                f'waiting {OOM_WAIT_S}s')
            time.sleep(OOM_WAIT_S)


def ram_avail():
    """v8: MemAvailable of the node, bytes."""
    with open('/proc/meminfo') as fh:
        for ln in fh:
            if ln.startswith('MemAvailable:'):
                return int(ln.split()[1]) * 1024
    return 0


def fcache_build(store, p, nF, where):
    """v8: per chunk of the piece, the readout rows centred by their float64 mean and cast to float32 (Ff) and that
    mean (mu, float64 on the card): the same operations v7 ran for every row group, run once. where = 'gpu' keeps Ff
    on the card, 'cpu' in RAM (pinned when possible)."""
    out = []
    rd = read_ahead(store, [(p, j, cw, 0, nF) for j, cw in store.chunks(p)])
    try:
        for j, cw in store.chunks(p):
            F = to_dev64(next(rd))
            mu = F.mean(dim=0, keepdim=True)
            F -= mu
            Ff = F.float()
            del F
            if where == 'cpu':
                h = Ff.cpu()
                try:
                    h = h.pin_memory()
                except RuntimeError:
                    pass
                Ff = h
            out.append((Ff, mu))
    finally:
        rd.close()
    return out


def kernel_piece(store, p, nF, out):
    """K[all rows, readout rows] of the piece's columns, each chunk centred by the readout rows' mean (float64),
    float32 products, float64 sum on the GPU, in row groups sized from free GPU memory. out (N x nF, CPU): a float64
    sum over passes (a split layer: +=) or the float32 K of a whole layer (=). v8: when the rows take more than two
    groups, the centred readout rows of every chunk are computed once (on the card if that leaves the groups at least
    as big, else in RAM if the node has room) instead of once per group; X rows below nF come from them; the same
    values (row groups may differ in size: float32 products vary in the last bits with the grouping, v5 rule)."""
    products_prec()
    N = store.N
    add = out.dtype == np.float64
    chunks = store.chunks(p)
    width = sum(cw for _, cw in chunks)
    per_row = nF * 20 + CHUNK * 16  # Kg float64 + the float32 product + a float64 temporary if torch makes one
    fbytes = nF * width * 4

    def rows_now(cache):
        held = nF * CHUNK * 16 if cache is None else (nF * CHUNK * 4 if cache[0][0].device.type == 'cpu' else 0)
        return max(1024, min(N, int((0.8 * gpu_free() - held - 3e9) // per_row)))

    cache, where = None, 'none'
    R0 = rows_now(None)
    if -(-N // R0) > 2:
        free = gpu_free()
        if fbytes + nF * CHUNK * 16 <= 0.8 * free - 3e9 and int((0.8 * (free - fbytes) - 3e9) // per_row) >= R0:
            where = 'gpu'
        elif fbytes <= 16e9 and ram_avail() >= fbytes + 100e9:
            where = 'cpu'
    if where != 'none':
        t = time.time()
        try:
            cache = fcache_build(store, p, nF, where)
        except Exception as e:  # noqa: BLE001 (re-raised unless out of memory)
            if not is_oom(e):
                raise
            cache, where = None, 'none'
            gc.collect()
            torch.cuda.empty_cache()
        log(f'  products: readout rows centred once, kept on {where} ({fbytes / 1e9:.1f} GB, {time.time() - t:.0f}s)')
    R, r0, tries = rows_now(cache), 0, 0
    while r0 < N:
        r1 = min(N, r0 + R)
        x0 = max(r0, nF)  # v8: X rows below nF are readout rows: taken from Ff (the same values), not read again
        reqs = []
        for j, cw in chunks:
            if cache is None:
                reqs.append((p, j, cw, 0, nF))
            if x0 < r1:
                reqs.append((p, j, cw, x0, r1))
        rd = read_ahead(store, reqs)
        Kg = F = Ff = X = Xf = mu = parts = None
        err = None
        try:
            Kg = torch.zeros((r1 - r0, nF), dtype=torch.float64, device=DEV)
            for jj, (j, cw) in enumerate(chunks):
                if cache is None:
                    F = to_dev64(next(rd))
                    mu = F.mean(dim=0, keepdim=True)
                    F -= mu
                    Ff = F.float()
                    F = None
                else:
                    Ff, mu = cache[jj]
                    if not Ff.is_cuda:
                        Ff = Ff.to(DEV, non_blocking=False)
                parts = []
                if r0 < nF:
                    parts.append(Ff[r0:min(r1, nF)])
                if x0 < r1:
                    X = to_dev64(next(rd))
                    X -= mu
                    parts.append(X.float())
                    X = None
                mu = None
                Xf = torch.cat(parts) if len(parts) > 1 else parts[0].clone()
                parts = None
                Kg += torch.mm(Xf, Ff.T)
                Ff = Xf = None
        except Exception as e:  # noqa: BLE001 (re-raised unless out of memory)
            if not is_oom(e):
                raise
            err = f'{type(e).__name__}: {str(e)[:120]}'
        finally:
            rd.close()
        if err is not None:  # v6: nothing of this group reached out; free it, wait, re-size, redo it
            Kg = F = Ff = X = Xf = mu = parts = None
            if cache is not None and cache[0][0].is_cuda:  # v8: the card got tighter: move the kept rows to RAM
                cache = [(c.cpu(), m) for c, m in cache]
                log('  products: kept readout rows moved from the card to RAM')
            gc.collect()
            torch.cuda.empty_cache()
            tries += 1
            if tries > OOM_TRIES:
                raise RuntimeError(f'kernel products: GPU out of memory {OOM_TRIES} times (last: {err})')
            if tries == 1 or tries % 10 == 0:
                log(f'  products: GPU out of memory at rows {r0}:{r1} (try {tries}, '
                    f'{torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free): {err}; waiting {OOM_WAIT_S}s')
            time.sleep(OOM_WAIT_S)
            R = rows_now(cache)
            continue
        for a in range(0, r1 - r0, 8192):
            blk = Kg[a:a + 8192].cpu().numpy()
            if add:
                out[r0 + a:r0 + a + blk.shape[0]] += blk
            else:
                out[r0 + a:r0 + a + blk.shape[0]] = blk
            del blk
        Kg = None
        torch.cuda.empty_cache()
        r0 = r1
    del cache
    torch.cuda.empty_cache()


# ---------------- bl_sz_score.py readout (functions copied verbatim) ----------------
LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21


def make_gblock(G):
    def gblock(ri, ci):
        """G[ri][:, ci] as a float64 GPU tensor, built from row chunks (rows gathered in RAM, columns on the GPU)."""
        out = torch.empty((len(ri), len(ci)), dtype=torch.float64, device=RDEV)
        ct = torch.as_tensor(ci, device=RDEV)
        for a in range(0, len(ri), 4096):
            chunk = torch.from_numpy(G[ri[a:a + 4096]]).to(RDEV)
            out[a:a + chunk.shape[0]] = chunk[:, ct].double()
            del chunk
        return out
    return gblock


def g_centre(Ktt, others):
    """Centre Ktt (train x train) and every other x train block with the means over the training rows."""
    m = Ktt.mean(dim=0)
    mm = m.mean()
    for Ko in others:
        mo = Ko.mean(dim=1)
        Ko.sub_(m[None, :]).sub_(mo[:, None]).add_(mm)
    Ktt.sub_(m[None, :]).sub_(m[:, None]).add_(mm)
    return m, mm


def centre_rows(Ko, m, mm):
    mo = Ko.mean(dim=1)
    Ko.sub_(m[None, :]).sub_(mo[:, None]).add_(mm)


def chol_coef(Ktt, d0, Yc, alpha):
    """(Ktt + alpha I)^-1 Yc via one Cholesky; Ktt's diagonal is shifted in place and put back from d0 exactly.
    None if not positive definite at this alpha."""
    Ktt.diagonal().copy_(d0 + alpha)
    L, info = torch.linalg.cholesky_ex(Ktt)
    Ktt.diagonal().copy_(d0)
    if int(info) != 0:
        del L
        return None
    coef = torch.cholesky_solve(Yc, L)
    del L
    return coef


def residual(Ktt, coef, Yc, alpha):
    r = Ktt @ coef
    r.add_(coef, alpha=alpha).sub_(Yc)
    return float(torch.linalg.norm(r) / torch.linalg.norm(Yc))


class Task:
    """Targets and scoring for one task kind on given train / val / test rows (positions into the rows csv)."""

    def __init__(self, kind, lab, items, tr, va, te):
        self.kind = kind
        use = np.concatenate([tr, va, te])
        if kind == 'class':
            self.classes = sorted(set(lab[tr]))
            assert set(lab[va]) <= set(self.classes), 'a val class without training photos'
            pos = {c: k for k, c in enumerate(self.classes)}
            self.code = {s: np.array([pos.get(c, -1) for c in lab[ix]]) for s, ix in (('tr', tr), ('va', va), ('te', te))}
        elif kind == 'choice':
            y = np.full(len(lab), -1, dtype=np.int64)
            y[use] = [int(v) for v in lab[use]]
            assert set(np.unique(y[use])) <= {0, 1}
            self.y = y
            self.opt = {s: self.options(items[ix], y[ix]) for s, ix in (('va', va), ('te', te))}
            self.item_names = {s: items[ix][self.opt[s][:, 0]] for s, ix in (('va', va), ('te', te))}
        elif kind == 'regress':
            self.y = np.full(len(lab), np.nan)
            self.y[use] = [float(v) for v in lab[use]]
        else:
            raise ValueError(kind)
        self.tr, self.va, self.te = tr, va, te

    @staticmethod
    def options(it, y):
        """(n_items, n_options) positions of each item's options (in row order), one right option per item."""
        codes, uniq = pd.factorize(it)
        order = np.argsort(codes, kind='stable')
        counts = np.bincount(codes)
        assert (counts == counts[0]).all(), 'items with different numbers of options'
        opt = order.reshape(len(uniq), counts[0])
        assert (y[opt].sum(axis=1) == 1).all(), 'an item without exactly one right option'
        return opt

    def targets(self):
        if self.kind == 'class':
            c = self.code['tr']
            Y = np.zeros((len(c), len(self.classes)))
            Y[np.arange(len(c)), c] = 1.0
            return Y
        return self.y[self.tr].astype(np.float64)[:, None]

    def score(self, s, split):
        ix = self.va if split == 'va' else self.te
        if self.kind == 'class':
            return int((s.argmax(axis=1) == self.code[split]).sum())
        if self.kind == 'choice':
            S = s[:, 0][self.opt[split]]
            pick = self.opt[split][np.arange(len(S)), S.argmax(axis=1)]
            return int(self.y[ix][pick].sum())
        return float(spearmanr(s[:, 0], self.y[ix]).correlation)

    def n_scored(self, split):
        ix = self.va if split == 'va' else self.te
        return len(self.opt[split]) if self.kind == 'choice' else len(ix)

    def item_answers(self, s, split, classes=None):
        if self.kind == 'class':
            p = s.argmax(axis=1)
            return (p == self.code[split]).astype(np.uint8), p.astype(np.int32)
        if self.kind == 'choice':
            S = s[:, 0][self.opt[split]]
            a = S.argmax(axis=1)
            pick = self.opt[split][np.arange(len(S)), a]
            return self.y[self.te][pick].astype(np.uint8), a.astype(np.int8)
        return None, s[:, 0].astype(np.float32)


def rate(kind, v, n):
    return v / n if kind in ('class', 'choice') else v


def key(v):
    return -np.inf if v is None or v != v else v


def better(v, best):
    if key(v) == -np.inf:
        return False
    return best is None or key(v) >= key(best)


def refit_targets(task, tv, lab):
    if task.kind == 'class':
        pos = {c: k for k, c in enumerate(task.classes)}
        c = np.array([pos.get(v, -1) for v in lab[tv]])
        Y = np.zeros((len(tv), len(task.classes)))
        Y[np.arange(len(tv))[c >= 0], c[c >= 0]] = 1.0
        return Y
    return task.y[tv].astype(np.float64)[:, None]


def predict(gblock, rows_, cols, m, mm, coef, ybar):
    """Predictions for rows_ in chunks; each chunk centred with the train means and its own row means."""
    out = []
    for a in range(0, len(rows_), 8192):
        Ko = gblock(rows_[a:a + 8192], cols)
        centre_rows(Ko, m, mm)
        out.append((Ko @ coef + ybar).cpu().numpy())
        del Ko
    return np.concatenate(out) if out else np.zeros((0, coef.shape[1]))


def score_kernel(K, rows, nF):
    """The bl_sz_score.py readout at its 50k size on K[all rows, readout rows]. Returns (line, keep, extra)."""
    gblock = make_gblock(K)
    task_names = [x for x in pd.unique(rows['task'].values[:nF]) if x]
    assert len(task_names) == 1, task_names
    task_name = task_names[0]
    kinds = pd.unique(rows['kind'].values[:nF])
    assert len(kinds) == 1, kinds
    kind = kinds[0]
    sp = rows['split'].values
    tr, va, te = (np.flatnonzero(sp == k) for k in ('train', 'val', 'test'))
    ex = np.flatnonzero(sp == 'extra')
    assert len(tr) + len(va) == nF and (np.concatenate([tr, va]) == np.arange(nF)).all()
    lab_all, item_all = rows['label'].values, rows['item'].values
    task = Task(kind, lab_all, item_all, tr, va, te)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    Ktt, Kvt = gblock(tr, tr), gblock(va, tr)
    assert torch.isfinite(Ktt).all() and torch.isfinite(Kvt).all()
    m, mm = g_centre(Ktt, [Kvt])
    n = Ktt.shape[0]
    md = float(torch.diagonal(Ktt).sum() / n)
    d0 = Ktt.diagonal().clone()
    Y = torch.as_tensor(task.targets(), device=RDEV)
    ybar = Y.mean(dim=0)
    Yc = Y - ybar
    val, failed, k_best, v_best, coef_best = [], [], -1, None, None
    for k, lam in enumerate(LAMS):
        coef = chol_coef(Ktt, d0, Yc, float(lam) * md)
        if coef is None:
            val.append(None)
            failed.append(k)
            continue
        v = task.score((Kvt @ coef + ybar).cpu().numpy(), 'va')
        val.append(v)
        if better(v, v_best):
            k_best, v_best, coef_best = k, v, coef
        else:
            del coef
    assert k_best >= 0, f'{task_name}: the Cholesky failed at every lam'
    lam = float(LAMS[k_best])
    res_fit = residual(Ktt, coef_best, Yc, lam * md)
    del Ktt, Kvt, d0, Y, Yc
    torch.cuda.empty_cache()
    te_fit = predict(gblock, te, tr, m, mm, coef_best, ybar)
    ex_fit = predict(gblock, ex, tr, m, mm, coef_best, ybar)
    torch.cuda.synchronize()
    t_fit = round(time.time() - t1, 1)
    del coef_best
    torch.cuda.empty_cache()
    t2 = time.time()
    tv = np.concatenate([tr, va])
    K2 = gblock(tv, tv)
    m2, mm2 = g_centre(K2, [])
    md2 = float(torch.diagonal(K2).sum() / K2.shape[0])
    d02 = K2.diagonal().clone()
    Y2 = torch.as_tensor(refit_targets(task, tv, lab_all), device=RDEV)
    ybar2 = Y2.mean(dim=0)
    Yc2 = Y2 - ybar2
    k2, coef2 = k_best, None
    while k2 < len(LAMS):
        coef2 = chol_coef(K2, d02, Yc2, float(LAMS[k2]) * md2)
        if coef2 is not None:
            break
        k2 += 1
    assert coef2 is not None, f'{task_name}: refit Cholesky failed at every lam >= the picked one'
    lam2 = float(LAMS[k2])
    res_refit = residual(K2, coef2, Yc2, lam2 * md2)
    del K2, d02, Y2, Yc2
    torch.cuda.empty_cache()
    te_refit = predict(gblock, te, tv, m2, mm2, coef2, ybar2)
    ex_refit = predict(gblock, ex, tv, m2, mm2, coef2, ybar2)
    torch.cuda.synchronize()
    t_refit = round(time.time() - t2, 1)
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del coef2
    torch.cuda.empty_cache()
    nv = task.n_scored('va')
    line = dict(task=task_name, kind=kind, size='50k', n_train=len(tr), n_val=len(va), n_test=len(te),
                n_extra=len(ex), n_val_scored=nv, lam=lam, lam_refit=lam2, val=rate(kind, v_best, nv),
                n_failed_lams=len(failed), failed_lams=' '.join(f'{LAMS[k]:.1e}' for k in failed),
                val_path=' '.join('nan' if v is None else f'{rate(kind, v, nv):.6f}' for v in val),
                resid_fit=res_fit, resid_refit=res_refit, t_fit_s=t_fit, t_refit_s=t_refit, peak_gpu_gb=peak)
    keep, extra = {}, {}
    if len(te):
        nt = task.n_scored('te')
        line.update(n_test_scored=nt, test_fit=rate(kind, task.score(te_fit, 'te'), nt),
                    test_refit=rate(kind, task.score(te_refit, 'te'), nt))
        keep['test_set_rows'] = rows['row'].values[te].astype(np.int32)
        for route, s in (('fit', te_fit), ('refit', te_refit)):
            right, ans = task.item_answers(s, 'te')
            if right is not None:
                keep['right_' + route] = right
            keep['answer_' + route] = ans
        if kind == 'choice':
            keep['test_items'] = task.item_names['te'].astype(str)
    if kind == 'class':
        line['n_classes_train'] = len(task.classes)
        keep['classes'] = np.asarray(task.classes)
    if len(ex):
        extra = dict(classes=np.asarray(task.classes), set=rows['set'].values[ex].astype(str),
                     set_rows=rows['row'].values[ex].astype(np.int32),
                     scores_fit=ex_fit.astype(np.float32), scores_refit=ex_refit.astype(np.float32))
    log(f'  {task_name} lam {lam:.1e} (refit {lam2:.1e}) val {line["val"]:.4f} '
        f'test {line.get("test_fit", float("nan")):.4f} refit {line.get("test_refit", float("nan")):.4f} '
        f'failed {len(failed)} {t_fit}s+{t_refit}s peak {peak} GB')
    return line, keep, extra


# ---------------- v2: float32 eigh readout (BBScore GPUKernelRidgeCV method, v1's lam grid and pick rule) ----------------
F32_READOUT = ('float32 eigh (BBScore GPUKernelRidgeCV method; v3: cupy cusolverDnXsyevd, in place): blocks of K in float32 on the GPU, centred on the train '
               'rows (means summed in float64, subtracted in float32), eigenvalues floored at 0, w = 1/(eigenvalue + '
               'alpha), w = 0 on the eigenvector most aligned with the constant vector, alpha = lam x mean diagonal, '
               '21 lams, lam picked on val (ties to the larger lam), refit on train + val at the same lam, TF32 off')


def make_gblock32(G):
    def gblock(ri, ci):
        """G[ri][:, ci] as a float32 GPU tensor (rows gathered in RAM in 4,096-row chunks)."""
        out = torch.empty((len(ri), len(ci)), dtype=torch.float32, device=DEV)
        ct = torch.as_tensor(ci, device=DEV)
        for a in range(0, len(ri), 4096):
            chunk = torch.from_numpy(G[ri[a:a + 4096]]).to(DEV)
            out[a:a + chunk.shape[0]] = chunk[:, ct]
            del chunk
        return out
    return gblock


def sum64(A, dim):
    """Sum of a float32 GPU matrix over dim 0 or 1, accumulated in float64 in 4,096-row blocks (torch would otherwise
    make a float64 copy of the whole matrix)."""
    if dim == 0:
        s = torch.zeros(A.shape[1], dtype=torch.float64, device=A.device)
        for a in range(0, A.shape[0], 4096):
            s += A[a:a + 4096].double().sum(dim=0)
        return s
    return torch.cat([A[a:a + 4096].double().sum(dim=1) for a in range(0, A.shape[0], 4096)])


def train_means32(Ktt):
    """v1's g_centre means (over the uncentred train block), summed in float64, returned float32."""
    m = sum64(Ktt, 0) / Ktt.shape[0]
    return m.float(), m.mean().float()


def centre_train32(Ktt, m, mm):
    Ktt.sub_(m[None, :]).sub_(m[:, None]).add_(mm)


def centre_rows32(Ko, m, mm):
    mo = (sum64(Ko, 1) / Ko.shape[1]).float()
    Ko.sub_(m[None, :]).sub_(mo[:, None]).add_(mm)


_CP = {}


def cupy_mod():
    """v3: cupy, allocating through torch's caching allocator (torch is imported first, so cupy finds the cuBLAS /
    cuSOLVER of the torch wheel)."""
    if 'cp' not in _CP:
        import cupy as cp
        from cupy.linalg._eigenvalue import _syevd

        def alloc(size):
            t = torch.empty(max(int(size), 1), dtype=torch.uint8, device=DEV)
            return cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(t.data_ptr(), size, t), 0)
        cp.cuda.set_allocator(alloc)
        _CP['cp'], _CP['syevd'] = cp, _syevd
    return _CP['cp'], _CP['syevd']


def eig32(K):
    """v3: float32 eigh of a centred train block with cupy's syevd (cusolverDnXsyevd, 64-bit API), in place. K's
    lower triangle is read (BBScore's cp.linalg.eigh default UPLO='L' on the row-major array; K.T is the same memory in
    column-major order, whose 'U' triangle is K's lower one). Afterwards K's memory holds the eigenvectors (row k of K
    = eigenvector k), so Q = K.T (a view). Returns ascending eigenvalues, Q, where, seconds."""
    cp, syevd = cupy_mod()
    assert K.dtype == torch.float32 and K.is_contiguous() and K.shape[0] == K.shape[1]
    torch.cuda.synchronize()
    t = time.time()
    a = cp.from_dlpack(K)
    w, v = syevd(a.T, 'U', True, overwrite_a=True)
    assert v.data.ptr == a.data.ptr, 'eigh did not run in place'
    ev = torch.from_dlpack(w).clone()
    del w, v, a
    torch.cuda.synchronize()
    return ev, K.T, 'cuda', round(time.time() - t, 1)


def residual32(gblock, ix, m, mm, coef, Yc, alpha):
    """v3: v1's residual ||(K + alpha I) coef - Yc|| / ||Yc|| on the centred train block K = gblock(ix, ix), rebuilt
    from the products in 8,192-row blocks (the block itself was overwritten by the in-place eigh)."""
    ss = 0.0
    for a in range(0, len(ix), 8192):
        Ko = gblock(ix[a:a + 8192], ix)
        Ko.sub_(m[None, :]).sub_(m[a:a + 8192, None]).add_(mm)
        r = Ko @ coef
        r.add_(coef[a:a + 8192], alpha=alpha).sub_(Yc[a:a + 8192])
        ss += float(r.double().pow(2).sum())
        del Ko, r
    return ss ** 0.5 / float(torch.linalg.norm(Yc))


OOM_WAIT_S, OOM_TRIES = 120, 360


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e).lower() or \
        type(e).__name__ == 'OutOfMemoryError'


def score_kernel_f32_wait(K, rows, nF, refit64=False):
    """v3: the f32 readout; on a GPU out-of-memory error the attempt is freed and the readout restarts after
    OOM_WAIT_S (cards are shared), at most OOM_TRIES attempts. v4: refit64 = the f32h readout."""
    for k in range(OOM_TRIES):
        err = None
        try:
            return score_kernel_f32(K, rows, nF, refit64)
        except Exception as e:  # noqa: BLE001 (re-raised unless out of memory)
            if not is_oom(e):
                raise
            err = f'{type(e).__name__}: {str(e)[:160]}'
        gc.collect()
        torch.cuda.empty_cache()
        if k % 10 == 0:
            log(f'  readout: GPU out of memory (attempt {k + 1}, {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free): '
                f'{err}; retrying every {OOM_WAIT_S}s')
        time.sleep(OOM_WAIT_S)
    raise RuntimeError(f'f32 readout: GPU out of memory in {OOM_TRIES} attempts')


class Eig:
    """One centred train block, solved once for every lam: eigenvalues floored at 0, eigenvectors, the index of the
    eigenvector most aligned with the constant vector (its w is set to 0, as BBScore), and Q^T Yc."""

    def __init__(self, K, Yc):
        n = K.shape[0]
        ev, self.Q, where, secs = eig32(K)
        qs = self.Q.sum(dim=0)
        self.i0 = int(qs.abs().argmax())
        self.ev_min_raw = float(ev[0])
        self.info = dict(eig_where=where, eig_s=secs, eig_min_raw=self.ev_min_raw, eig_max=float(ev[-1]),
                         n_eig_neg=int((ev < 0).sum()), const_align=float(qs[self.i0].abs()) / n ** 0.5,
                         const_eig=float(ev[self.i0]))
        self.ev = ev.clamp(min=0)
        del ev, qs
        self.QtY = self.Q.T @ Yc

    def z(self, alpha):
        w = 1.0 / (self.ev + alpha)
        w[self.i0] = 0.0
        return w[:, None] * self.QtY

    def coef(self, alpha):
        return self.Q @ self.z(alpha)

    def would_fail(self, md):
        """Lams at which (smallest raw eigenvalue + alpha) <= 0, i.e. where a Cholesky of this float32 block would
        likely fail."""
        return ' '.join(f'{lam:.1e}' for lam in LAMS if self.ev_min_raw + float(lam) * md <= 0)


def predict32(gblock, rows_, cols, m, mm, coef, ybar):
    """v1's predict in float32 (ybar added in float64)."""
    out = []
    for a in range(0, len(rows_), 8192):
        Ko = gblock(rows_[a:a + 8192], cols)
        centre_rows32(Ko, m, mm)
        out.append((Ko @ coef).double().add_(ybar).cpu().numpy())
        del Ko
    return np.concatenate(out) if out else np.zeros((0, coef.shape[1]))


F32H_READOUT = ('v4 f32h: lam search and fit route = the float32 eigh readout above on the train rows (GPU); refit '
                'route = v1 float64 Cholesky on train + val at the picked lam (step up while not positive definite), '
                'on the device given by --ref_dev')


def refit_f64(K, task, tr, va, te, ex, lab_all, k_best, task_name):
    """v4: v1's refit block (score_kernel lines 'tv = ...' to the refit predictions), unchanged, on RDEV."""
    gb64 = make_gblock(K)
    tv = np.concatenate([tr, va])
    K2 = gb64(tv, tv)
    m2, mm2 = g_centre(K2, [])
    md2 = float(torch.diagonal(K2).sum() / K2.shape[0])
    d02 = K2.diagonal().clone()
    Y2 = torch.as_tensor(refit_targets(task, tv, lab_all), device=RDEV)
    ybar2 = Y2.mean(dim=0)
    Yc2 = Y2 - ybar2
    k2, coef2 = k_best, None
    while k2 < len(LAMS):
        coef2 = chol_coef(K2, d02, Yc2, float(LAMS[k2]) * md2)
        if coef2 is not None:
            break
        k2 += 1
    assert coef2 is not None, f'{task_name}: refit Cholesky failed at every lam >= the picked one'
    lam2 = float(LAMS[k2])
    res_refit = residual(K2, coef2, Yc2, lam2 * md2)
    del K2, d02, Y2, Yc2
    te_refit = predict(gb64, te, tv, m2, mm2, coef2, ybar2)
    ex_refit = predict(gb64, ex, tv, m2, mm2, coef2, ybar2)
    del coef2
    return lam2, res_refit, te_refit, ex_refit


def score_kernel_f32(K, rows, nF, refit64=False):
    """v1's score_kernel with the float32 eigh solve. Same outputs; no lam can fail (n_failed_lams 0, lam_refit =
    lam); eigen diagnostics added to the line. v4: refit64 -> the refit route is v1's float64 Cholesky refit."""
    products_prec()
    gblock = make_gblock32(K)
    task_names = [x for x in pd.unique(rows['task'].values[:nF]) if x]
    assert len(task_names) == 1, task_names
    task_name = task_names[0]
    kinds = pd.unique(rows['kind'].values[:nF])
    assert len(kinds) == 1, kinds
    kind = kinds[0]
    sp = rows['split'].values
    tr, va, te = (np.flatnonzero(sp == k) for k in ('train', 'val', 'test'))
    ex = np.flatnonzero(sp == 'extra')
    assert len(tr) + len(va) == nF and (np.concatenate([tr, va]) == np.arange(nF)).all()
    lab_all, item_all = rows['label'].values, rows['item'].values
    task = Task(kind, lab_all, item_all, tr, va, te)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    Ktt = gblock(tr, tr)
    assert torch.isfinite(Ktt).all()
    m, mm = train_means32(Ktt)
    centre_train32(Ktt, m, mm)
    n = Ktt.shape[0]
    md = float(Ktt.diagonal().double().sum() / n)
    Y = torch.as_tensor(task.targets(), device=DEV)
    ybar = Y.mean(dim=0)
    Yc = (Y - ybar).float()
    E = Eig(Ktt, Yc)
    Kvt = gblock(va, tr)
    assert torch.isfinite(Kvt).all()
    centre_rows32(Kvt, m, mm)
    KvQ = Kvt @ E.Q
    del Kvt
    val, k_best, v_best = [], -1, None
    for k, lam in enumerate(LAMS):
        v = task.score((KvQ @ E.z(float(lam) * md)).double().add_(ybar).cpu().numpy(), 'va')
        val.append(v)
        if better(v, v_best):
            k_best, v_best = k, v
    del KvQ
    assert k_best >= 0, f'{task_name}: no lam gave a finite val score'
    lam = float(LAMS[k_best])
    coef = E.coef(lam * md)
    res_fit = residual32(gblock, tr, m, mm, coef, Yc, lam * md)
    diag = {k + '_fit': v for k, v in E.info.items()}
    diag['would_fail_fit'] = E.would_fail(md)
    del Ktt, E, Y, Yc
    torch.cuda.empty_cache()
    te_fit = predict32(gblock, te, tr, m, mm, coef, ybar)
    ex_fit = predict32(gblock, ex, tr, m, mm, coef, ybar)
    torch.cuda.synchronize()
    t_fit = round(time.time() - t1, 1)
    del coef
    torch.cuda.empty_cache()
    t2 = time.time()
    if refit64:
        lam2, res_refit, te_refit, ex_refit = refit_f64(K, task, tr, va, te, ex, lab_all, k_best, task_name)
        diag['eig_s_refit'] = 0.0
    else:
        tv = np.concatenate([tr, va])
        K2 = gblock(tv, tv)
        m2, mm2 = train_means32(K2)
        centre_train32(K2, m2, mm2)
        md2 = float(K2.diagonal().double().sum() / K2.shape[0])
        Y2 = torch.as_tensor(refit_targets(task, tv, lab_all), device=DEV)
        ybar2 = Y2.mean(dim=0)
        Yc2 = (Y2 - ybar2).float()
        E2 = Eig(K2, Yc2)
        lam2 = lam
        coef2 = E2.coef(lam2 * md2)
        res_refit = residual32(gblock, tv, m2, mm2, coef2, Yc2, lam2 * md2)
        diag.update({k + '_refit': v for k, v in E2.info.items()})
        diag['would_fail_refit'] = E2.would_fail(md2)
        del K2, E2, Y2, Yc2
        torch.cuda.empty_cache()
        te_refit = predict32(gblock, te, tv, m2, mm2, coef2, ybar2)
        ex_refit = predict32(gblock, ex, tv, m2, mm2, coef2, ybar2)
        del coef2
    torch.cuda.synchronize()
    t_refit = round(time.time() - t2, 1)
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    torch.cuda.empty_cache()
    nv = task.n_scored('va')
    line = dict(task=task_name, kind=kind, size='50k', n_train=len(tr), n_val=len(va), n_test=len(te),
                n_extra=len(ex), n_val_scored=nv, lam=lam, lam_refit=lam2, val=rate(kind, v_best, nv),
                n_failed_lams=0, failed_lams='',
                val_path=' '.join('nan' if v is None else f'{rate(kind, v, nv):.6f}' for v in val),
                resid_fit=res_fit, resid_refit=res_refit, t_fit_s=t_fit, t_refit_s=t_refit, peak_gpu_gb=peak)
    keep, extra = {}, {}
    if len(te):
        nt = task.n_scored('te')
        line.update(n_test_scored=nt, test_fit=rate(kind, task.score(te_fit, 'te'), nt),
                    test_refit=rate(kind, task.score(te_refit, 'te'), nt))
        keep['test_set_rows'] = rows['row'].values[te].astype(np.int32)
        for route, s in (('fit', te_fit), ('refit', te_refit)):
            right, ans = task.item_answers(s, 'te')
            if right is not None:
                keep['right_' + route] = right
            keep['answer_' + route] = ans
        if kind == 'choice':
            keep['test_items'] = task.item_names['te'].astype(str)
    if kind == 'class':
        line['n_classes_train'] = len(task.classes)
        keep['classes'] = np.asarray(task.classes)
    if len(ex):
        extra = dict(classes=np.asarray(task.classes), set=rows['set'].values[ex].astype(str),
                     set_rows=rows['row'].values[ex].astype(np.int32),
                     scores_fit=ex_fit.astype(np.float32), scores_refit=ex_refit.astype(np.float32))
    line["_v2"] = dict(readout=F32_READOUT + ('; ' + F32H_READOUT + f' ({args.ref_dev})' if refit64 else ''), **diag)
    log(f'  [{"f32h" if refit64 else "f32"}] {task_name} lam {lam:.1e} (refit {lam2:.1e}) val {line["val"]:.4f} '
        f'test {line.get("test_fit", float("nan")):.4f} refit {line.get("test_refit", float("nan")):.4f} '
        f'eig {diag["eig_where_fit"]} {diag["eig_s_fit"]}s+{diag["eig_s_refit"]}s, min raw '
        f'{diag["eig_min_raw_fit"]:.3g}, would fail [{diag["would_fail_fit"]}] {t_fit}s+{t_refit}s peak {peak} GB')
    return line, keep, extra


# ---------------- per group ----------------
def outputs(g, name):
    if g in KERNEL_GROUPS:
        return [os.path.join(args.out, 'scores', g, name + '.csv')]
    o = [os.path.join(args.out, 'grams', g, name + '.npy')]
    if g == 'things':
        o.append(os.path.join(args.out, 'grams', 'things_raw', name + '.npy'))
    return o


def common_info(l, widths, shapes, dtype, n_passes, wmax, fp16_bad):
    info = dict(model_identifier=args.model, layer_name=l, out_name=NAMES[l], n_features_flat=int(widths[l]),
                d_hint=int(DIMS[l]), per_sample_shape=shapes[l], n_nonfinite=0,
                autocast_dtype='off' if dtype == 'fp32' else dtype, batch_size=BATCH, n_passes=int(n_passes),
                columns_per_pass_max=int(wmax), bbscore_root=BBS_ROOT, bbscore_commit=COMMIT,
                host=socket.gethostname(), job=JOB, gpu=GPU, torch=torch.__version__, extractor=VERSION,
                script_md5=SCRIPT_MD5, memmap_cap_gb=MEMMAP_CAP_GB, full_width=True)
    if dtype != 'fp16' and l in fp16_bad:
        info['n_nonfinite_fp16'] = int(fp16_bad[l])
    if dtype == 'fp32':
        info['fp32_run'] = (os.environ.get('BL_FP32_RUNNER', '') +
                            ': model and input float32, autocast off, TF32 off in the forward pass')
    return info


def finish_gram(g, l, G, info, md5s, N, Graw=None):
    G = G.cpu().numpy()
    side = dict(info, n_rows=int(N), rows_md5=md5s[g], image_order=f'{g}_rows.csv row order',
                gram_device='cuda: float32 products (TF32 off), float64 sum')
    d = os.path.join(args.out, 'grams', g)
    os.makedirs(d, exist_ok=True)
    if g == 'svrt':
        G = (G + G.transpose(0, 2, 1)) / 2.0
        tr = np.trace(G, axis1=1, axis2=2)
        if not (tr > 0).all():
            raise ValueError(f'degenerate svrt block, traces {tr}')
        side['trace'] = [float(x) for x in tr]
        side['blocks'] = ('svrt problems 1..23 in row order, 4,000 rows each; each block centred by its own rows\' '
                          'mean and divided by its own trace')
        G = (G / tr[:, None, None]).astype(np.float32)
    else:
        G = (G + G.T) / 2.0
        tr = float(np.trace(G))
        if tr <= 0:
            raise ValueError(f'degenerate gram, trace={tr}')
        side['trace'] = tr
        G = (G / tr).astype(np.float32)
    if Graw is not None:
        dr = os.path.join(args.out, 'grams', 'things_raw')
        os.makedirs(dr, exist_ok=True)
        R = Graw.cpu().numpy()
        R = (R + R.T) / 2.0
        save_atomic(os.path.join(dr, NAMES[l] + '.npy'), lambda fh: np.save(fh, R))
        side['raw_gram'] = ('things_raw/<name>.npy: X X^T of the uncentred features, float64 products and sum, '
                            'symmetrised, not normalised, float64')
    json_atomic(os.path.join(d, NAMES[l] + '.json'), side)
    save_atomic(os.path.join(d, NAMES[l] + '.npy'), lambda fh: np.save(fh, G))


def f32h_or_f64(K, rows, nF):
    """v5: the f32h readout (v4, unchanged) when the card has room, else v1's float64 readout (unchanged) on RDEV."""
    why = ''
    for k in range(args.f32h_tries):
        gc.collect()
        torch.cuda.empty_cache()
        free, own = torch.cuda.mem_get_info()[0] / 1e9, torch.cuda.memory_allocated() / 1e9
        if free + own >= args.f32h_need_gb:
            try:
                return score_kernel_f32(K, rows, nF, refit64=True)
            except Exception as e:  # noqa: BLE001 (re-raised unless out of memory)
                if not is_oom(e):
                    raise
                why = f'GPU out of memory ({type(e).__name__})'
        else:
            why = f'{free:.1f} GB free on the card (+{own:.1f} own) < {args.f32h_need_gb:g}'
        if k + 1 < args.f32h_tries:
            time.sleep(OOM_WAIT_S)
    gc.collect()
    torch.cuda.empty_cache()
    log(f'  readout: f32h not run ({why}; {args.f32h_tries} tries) -> v1 float64 readout on {args.ref_dev}')
    res = score_kernel(K, rows, nF)
    res[0]['_v2'] = dict(readout=f'float64 Cholesky (v1 readout) on {args.ref_dev}; v5 fallback from f32h after '
                                 f'{args.f32h_tries} tries: {why}')
    return res


def finish_kernel(g, l, K, rows, nF, info, md5s):
    if not np.isfinite(K).all():
        raise ValueError(f'{g} {l}: non-finite kernel values')
    if g in KEEP_K:  # gate diagnostic only
        dk = os.path.join(args.out, 'kernels', g)
        os.makedirs(dk, exist_ok=True)
        save_atomic(os.path.join(dk, NAMES[l] + '.npy'), lambda fh: np.save(fh, K[:nF]))
    if args.readout in ('f32', 'both'):
        res = score_kernel_f32_wait(K, rows, nF)
    if args.readout == 'f32h':
        res = f32h_or_f64(K, rows, nF) if args.f32h_tries > 0 else score_kernel_f32_wait(K, rows, nF, refit64=True)
    if args.readout in ('f64', 'both'):
        res64 = score_kernel(K, rows, nF)
        res64[0]["_v2"] = dict(readout=f'float64 Cholesky (v1 readout) on {args.ref_dev}')
        if args.readout == 'f64':
            res = res64
        else:  # the reference first, so the main csv (the "layer done" mark) is written last
            write_kernel_out(os.path.join(args.out, 'scores_f64ref', g), g, l, *res64, rows, nF, info, md5s)
    write_kernel_out(os.path.join(args.out, 'scores', g), g, l, *res, rows, nF, info, md5s)


def write_kernel_out(d, g, l, line, keep, extra, rows, nF, info, md5s):
    v2 = line.pop("_v2", {})
    os.makedirs(d, exist_ok=True)
    name = NAMES[l]
    if extra:
        save_atomic(os.path.join(d, name + '.extra.npz'), lambda fh: np.savez(fh, **extra))
    save_atomic(os.path.join(d, name + '.items.npz'), lambda fh: np.savez_compressed(fh, **keep))
    info = dict(info, per_sample_shape=json.dumps(info['per_sample_shape']))
    line = dict(name=name, model=args.model, layer=l, group=g, **line, n_rows=len(rows), n_readout_rows=nF,
                rows_md5=' '.join(f'{s}:{m}' for s, m in md5s.items()),
                kernel='K[all rows, readout rows]: chunks centred by the readout rows\' mean (float64), float32 '
                       'products (TF32 off), float64 sum, stored float32',
                **{k: v for k, v in info.items() if k not in ('model_identifier', 'layer_name', 'out_name')}, **v2)
    p = os.path.join(d, name + '.csv')
    pd.DataFrame([line]).to_csv(p + '.tmp', index=False)
    os.replace(p + '.tmp', p)


def do_group(g, net_holder):
    rows, nF, md5s = group_rows(g)
    N = len(rows)
    paths = [os.path.join(args.img_root, s, p) for s, p in zip(rows['set'], rows['path'])]
    todo = [l for l in LAYERS if not (all(os.path.exists(o) for o in outputs(g, NAMES[l])) or
                                      os.path.exists(os.path.join(args.out, 'failed', g, NAMES[l] + '.json')))]
    log(f'group {g}: {N} rows (readout rows {nF}), {len(todo)} of {len(LAYERS)} layers to do')
    if not todo:
        return
    order = ['fp32'] if args.model in FP32_MODELS else (['bf16'] if args.model in BF16_MODELS else ['fp16', 'bf16'])
    fp16_bad = {}
    for dtype in order:
        if not todo:
            break
        net = net_holder(dtype)
        widths, shapes, dts = net.probe(paths, todo)
        # v9: a layer that comes out as float16 / bfloat16 is stored as such (--store32: float32 as in v8)
        sdt = {l: (dts[l] if dts[l] in (torch.float16, torch.bfloat16) and not args.store32 else torch.float32)
               for l in todo}
        isz = {l: 2 if sdt[l] != torch.float32 else 4 for l in todo}
        passes, wmax, free = plan_passes(todo, widths, N, args.work, isz)
        log(f'  {dtype}: widths {[widths[l] for l in todo]}; stored as {[str(sdt[l]).replace("torch.", "") for l in todo]}; '
            f'{len(passes)} passes, <= {wmax} float32 columns each ({free / 1e9:.0f} GB free disk)')
        timing = dict(model=args.model, group=g, dtype=dtype, n_rows=N, n_readout_rows=nF, batch_size=BATCH,
                      gpu=GPU, host=socket.gethostname(), job=JOB, script_md5=SCRIPT_MD5, free_disk_gb=free / 1e9,
                      columns_per_pass_max=wmax, widths={l: widths[l] for l in todo},
                      store_dtype={l: str(sdt[l]) for l in todo}, feature_dtype={l: str(dts[l]) for l in todo}, passes=[])
        acc, bad_layers = {}, set()
        for pi, pieces in enumerate(passes):
            store = Store(os.path.join(args.work, f'store_{g}.f32'), pieces, N, sdt)
            rec = dict(pieces=[list(p) for p in pieces], products_s={}, finish_s={})
            try:
                bad, rec['extract_s'] = oom_retry(lambda: run_pass(net, paths, pieces, store, widths), 'pass')  # v9b
                for p in pieces:
                    l = p[0]
                    if bad[l]:
                        log(f'  {l}: {bad[l]} non-finite values under {dtype}')
                        if dtype == 'fp16':
                            fp16_bad[l] = fp16_bad.get(l, 0) + bad[l]
                        bad_layers.add(l)
                    if l in bad_layers:
                        acc.pop(l, None)
                        acc.pop(l + '#raw', None)
                        continue
                    whole = p[1] == 0 and p[2] == widths[l]
                    t = time.time()
                    if g in KERNEL_GROUPS:
                        if l not in acc:
                            acc[l] = (np.empty((N, nF), dtype=np.float32) if whole
                                      else np.zeros((N, nF), dtype=np.float64))
                        kernel_piece(store, p, nF, acc[l])
                    else:
                        shape = (23, N // 23, N // 23) if g == 'svrt' else (N, N)
                        if l not in acc:  # v9: allocations and moves wait on a GPU out-of-memory error
                            acc[l] = oom_retry(lambda: torch.zeros(shape, dtype=torch.float64, device=DEV), 'gram sum')
                            if g == 'things':
                                acc[l + '#raw'] = oom_retry(lambda: torch.zeros(shape, dtype=torch.float64, device=DEV),
                                                           'gram sum')
                        for k in [l, l + '#raw'] if g == 'things' else [l]:
                            if not acc[k].is_cuda:
                                acc[k] = oom_retry(lambda: acc[k].to(DEV), 'gram sum')
                        gram_piece(store, p, acc[l], 'svrt' if g == 'svrt' else 'full', 23)
                        if g == 'things':
                            gram_piece(store, p, acc[l + '#raw'], 'raw')
                    torch.cuda.synchronize()
                    rec['products_s'][f'{l}[{p[1]}:{p[2]}]'] = round(time.time() - t, 1)
                    log(f'  {l} columns {p[1]}:{p[2]} products {time.time() - t:.0f}s')
                    if p[2] < widths[l]:  # more columns of this layer in the next pass
                        for k in [l, l + '#raw']:
                            if k in acc and torch.is_tensor(acc[k]):
                                acc[k] = acc[k].cpu()
                        continue
                    t = time.time()
                    info = common_info(l, widths, shapes, dtype, len(passes), wmax, fp16_bad)
                    if g in KERNEL_GROUPS:
                        K = acc.pop(l)
                        if K.dtype != np.float32:
                            K32 = K.astype(np.float32)
                            del K
                            K = K32
                        finish_kernel(g, l, K, rows, nF, info, md5s)
                        del K
                    else:
                        finish_gram(g, l, acc.pop(l), info, md5s, N, acc.pop(l + '#raw', None))
                    gc.collect()
                    torch.cuda.empty_cache()
                    rec['finish_s'][l] = round(time.time() - t, 1)
                    log(f'  {g} {NAMES[l]} done ({dtype}) {time.time() - t:.0f}s')
            finally:
                store.close()
            timing['passes'].append(rec)
        tdir = os.path.join(args.out, 'timing')
        os.makedirs(tdir, exist_ok=True)
        json_atomic(os.path.join(tdir, f'{args.model}__{g}__{dtype}__{JOB or "nojob"}_{int(time.time())}.json'),
                    timing)
        todo = sorted(bad_layers, key=LAYERS.index)
    for l in todo:
        log(f'  FAILED {g} {NAMES[l]}: non-finite features under {" and ".join(order)}')
        d = os.path.join(args.out, 'failed', g)
        os.makedirs(d, exist_ok=True)
        json_atomic(os.path.join(d, NAMES[l] + '.json'),
                    dict(model=args.model, layer=l, group=g, n_nonfinite_fp16=fp16_bad.get(l), order=order,
                         script_md5=SCRIPT_MD5, host=socket.gethostname(), job=JOB))


if __name__ == '__main__':
    COMMIT = bbs_commit()
    lay = pd.read_csv(args.layers, header=None, names=['layer', 'd', 'name'], dtype=str, keep_default_na=False)
    LAYERS = list(lay['layer'])
    DIMS = dict(zip(lay['layer'], lay['d'].astype(int)))
    NAMES = dict(zip(lay['layer'], lay['name']))
    assert len(set(LAYERS)) == len(LAYERS) and len(set(NAMES.values())) == len(LAYERS)
    assert all(n == f'{args.model}__{l}' for l, n in NAMES.items()), 'out names must be <model>__<layer>'
    groups = args.groups.split(',')
    assert all(g in GRAM_GROUPS or g in KERNEL_GROUPS for g in groups), groups
    KEEP_K = set(filter(None, args.keep_kernel.split(',')))
    assert KEEP_K <= set(groups) & set(KERNEL_GROUPS), KEEP_K
    log(f'{VERSION} md5 {SCRIPT_MD5}: {args.model}, {len(LAYERS)} layers, groups {groups}, batch {BATCH}, '
        f'workers {NWORK}, GPU {GPU}, force_wmax {args.force_wmax}, budget_gb {args.budget_gb:g}, readout {args.readout} (f64 on {args.ref_dev})')
    state = {'net': None}

    def net_holder(dtype):
        n = state['net']
        if n is not None and n.dtype == dtype:
            return n
        if n is not None:
            n.close()
            state['net'] = None
        state['net'] = Net(LAYERS, dtype)
        return state['net']

    for g in groups:
        do_group(g, net_holder)
    log(f'all groups done in {time.time() - T0:.0f}s')
