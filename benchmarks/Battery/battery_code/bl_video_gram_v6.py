#!/usr/bin/env python3
"""Before-learning paper, stage 1 (2026-11-19): Grams of several layers of one model on one video set.

The extraction path of the Physion runs (phys_scale_v5.py, md5 of the copy this was derived from is printed in the
log by the job script), without the Physion data classes and without any scoring.

Kept, so the features are made the way the Physion ones are:
  - each model's preprocess_fn / postprocess_fn / static flag, sequence_mode 'all', autocast fp16, inference mode;
    one forward hook per asked layer and one forward per chunk of --fwd_chunk videos (MultiExtractor, copied);
  - nan_to_num in fp32, LayerNorm over the last dimension (eps 1e-8, no affine), fp16, flattened T x D per video;
  - features on the job-local disk, block by block (one block = 65,536 columns); when the disk cannot hold every
    layer, the blocks are split over several video passes; Gram = fp32 products of the blocks (TF32 off) summed in
    float64 in column order. Full width: no subsample, no projection, no pooling.
New:
  - the videos are the rows of <set>_rows.csv (columns row,path,...), read from --vid_root;
  - frames. Physion takes the first 4 s at 10 frames a second (40 frames). In these sets the event that makes a
    video possible or impossible comes later in clips of other lengths (IntPhys 2: 10-12 s at 60 frames a second), so
    the 40 frames are spread evenly over the whole clip: indices round(linspace(0, n_frames - 1, 40)). The same
    40-frame list then goes through the model's own preprocess_fn, as a Physion clip does;
  - output per layer: <out_dir>/<model>__<layer>.npy = the raw N x N Gram in float64 (not centred, not scaled, as
    phys_scale_v5.py keeps it) and a json beside it, written last. A layer whose json exists is skipped.

v2 (2026-11-23): --fp32. Without it, v2 computes exactly what v1 did (only the json's extractor field says v2).
  S3D sets its model and input to fp16 and the forward runs under fp16 autocast. Its random twin keeps PyTorch's
  default init, under which activations shrink about 7x per block, so from mixed_3c on they fall below fp16's normal
  range and mixed_5c is all zeros. The user chose (2026-11-23) to rerun the S3D twin and the trained S3D in full
  precision. With --fp32:
  - the model is cast to float32 after get_model (the same weight values, widened; a twin's are its banked values),
    every floating parameter and buffer must then be float32; floating inputs are cast to float32 before the
    forward; autocast is off; TF32 stays off (as in v1). So the forward pass is true float32.
  - LayerNorm eps is relative to the video's own scale: before the LayerNorm, each video's features of a layer are
    divided by the square root of their mean row variance (mean over the T rows of the variance over the last
    dimension). LayerNorm is scale-free except for eps, so this equals eps = 1e-8 x that mean row variance. v1's
    absolute 1e-8 is negligible next to a normal layer's variance (~1) but not next to the twin's (~1e-18), where it
    would flatten the features. A video whose features are all zero keeps 0 (no division). The per-video mean row
    variances are summarised in the json (finfo.row_var), so the size of v1's eps next to them can be read off.
  - the json records precision 'fp32' and the eps rule; without --fp32 it records 'fp16 autocast' and 'absolute'.

v3 (2026-12-02, file bl_video_gram_v3.py; v2 stays as bl_video_gram.py for the jobs still running): bfloat16 autocast
  for TAU, dfm and dfm_lstm (BF16_MODELS). Under fp16 autocast their activations pass fp16's largest value (65,504), so
  some layers come out Inf/NaN (Stage 2 video run: TAU hid.enc.5, dfm model.enc.blocks.27 + model.enc.final_layer,
  dfm_lstm both layers, in every set). The user (2026-12-02): these models "need bf16 to run normally". This is how
  BBScore runs them (BBS_AUTOCAST_DTYPE=bf16) and how the photo run does (bl_photo_run.py, vg_gram_extract_v6.py).
  bfloat16 has float32's range, so nothing overflows. The only change is the autocast dtype: both wrappers keep their
  weights and inputs in float32 (dfm calls .float(); TAU loads float32), as under fp16 autocast; the LayerNorm, the
  fp16 feature store and the Gram are unchanged. Every other model computes exactly what v2 did (only the json's
  extractor field says v3). --fp32 together with a BF16_MODELS model stops the run (one precision rule per model).
  The json records precision 'bf16 autocast ...' for these models.

v4 (2026-12-14, file bl_video_gram_v4.py; v3 stays for the jobs on it): a tiled Gram for large N (SSv2, N = 43,650).
  v3 adds each 65,536-column block as G += (xc @ xc.T).double(): the float64 Gram (N x N x 8 bytes), the block in
  float32 (N x 65,536 x 4), the float32 product (N x N x 4) and its float64 copy (N x N x 8) are on the card at once,
  about 46 GiB for SSv2, more than an A40 has. With --gram_tile R (default 0 = v3's code, unchanged):
  - the block stays float16 on the card; for each tile pair (rows i0:i1, rows j0:j1, R rows each) the two row slices
    are widened to float32 and multiplied (fp32 product, TF32 off, as v3), and the product is added in place to
    G[i0:i1, j0:j1] in float64 (the same cast-then-add as v3's .double() add, without the N x N float64 copy).
    Every Gram entry is still the fp32 dot product over the same block's columns, summed in float64 in block order;
    only the shape of the fp32 matrix product changes, so entries can differ from v3 at float32 rounding.
  - --gram_dev cpu keeps G in host memory (numpy float64): each fp32 tile product is copied to the host and added
    there (numpy float32 -> float64 cast, then add: the same arithmetic as the card's float64 add). Card memory then
    holds only the float16 block and two float32 row slices; G costs N x N x 8 bytes of RAM instead.
  - card memory for SSv2 with R = 4,096: cuda ~21 GiB (G 14.2, block 5.3, slices 2), cpu ~7.5 GiB.
  - --dec_threads K (default 0 = decord's own choice, as v3) sets decord's decoder threads. SSv2's VP9 webm clips fail in
    decord 0.6.0's threaded decoder ("avcodec_send_packet ... -11", 63 of the first 64 clips) and all decode with
    K = 1 (2,183 of 2,183 sampled); on clips that decode both ways the 40 frames are byte-identical (SSv2 2, Diving48
    43, HMDB51 34, UCF101 34, Isik 13 of 13 checked, node4 2026-12-14), so K changes speed only.
  The json records extractor v4, gram_tile, gram_dev and dec_threads. Features, passes, LayerNorm and precision are
    v3's.

v5 (2026-12-14, file bl_video_gram_v5.py; v4 stays for the jobs on it): frame-major passes. When the features do not fit
  the disk budget, v4 runs every video through the model once per pass and keeps only that pass's columns. A layer's
  columns are frame-major (column = frame x D + unit), so a pass whose blocks cover columns a..b of a layer only needs
  frames a // D .. (b - 1) // D of it. With frame-major on, pass 0 is v4's pass (every frame, shapes and plan fixed
  there, non-finite counts taken there), and every later pass runs the model on the union of the frames its blocks
  touch, in frame order; a block's columns are read from the same place in the shorter feature row. The 40 frames are
  always decoded as v4 does; when the model's preprocess_fn on the needed frames alone gives exactly (torch.equal) the
  same tensors as on all 40, only the needed frames go through it (else all 40 do and the batch tensor is cut).
  Frame-major is used only when all of these hold: the model is static (frames go through it one by one), no --fp32
  (its eps uses a mean over frames), the batch is one tensor (B, frames, ...), every layer's feature is (frames, D),
  there is more than one pass, and a probe on the first batch of pass 0 passes: the first --fwd_chunk videos run
  again with only pass 1's frames (in a batch the size pass 1 will use) give features whose relative Frobenius
  difference from the full run's at those frames is at most --fm_tol (default 1e-3) for every layer. Otherwise every
  pass is v4's. Later passes forward up to --fwd_chunk x frames frames at a time (pass 0's size). Blocks, plan, Gram
  arithmetic and outputs are v4's; the json records extractor v5 and a frame_major entry (on, why not, probe
  differences, frames per pass). --no_fm turns it off.

v6 (2026-12-14, file bl_video_gram_v6.py; v5 stays for the jobs on it): one frame-major order over all layers. In v5
  the blocks are packed layer after layer, so a pass that holds the end of one layer and the start of the next needs
  nearly every frame (HMDB51 convnext_tiny, 2 layers, 3 passes: 40, 40 and 6 frames forwarded), and pass 0 always
  forwards all 40 frames. v6:
  - a probe batch (the first --load_batch videos, all frames) runs before pass 0: its first --fwd_chunk videos give
    the layer shapes and the plan, and the frame-major probe of v5 is run for the frames of every pass (not only
    pass 1); the preprocess-on-needed-frames check is run for every pass's frames on videos 0, N/2 and N-1.
  - with frame-major on, the plan walks the columns of all layers in one order (frame 0 of layer 1, frame 0 of layer
    2, ..., then frame 1 of each layer, ...) and cuts it every budget bytes, so each pass forwards one run of frames
    (consecutive passes share at most one frame) and pass 0 forwards only its own frames. Within a pass a layer's
    columns are one range a..b, cut into blocks of --gram_cols from a (v5 cuts from column 0, so block edges, and with
    them the float32 rounding of the block products, can differ; every Gram entry is still the fp32 products of
    blocks summed in float64 in column order).
  - the non-finite counts are taken, per layer, on the columns each pass keeps, and summed over passes (each column
    counted once).
  - with frame-major off (--no_fm, one pass, a model that is not static, --fp32, a batch that is not one
    (B, frames, ...) tensor, a layer that is not (frames, D), or a probe difference above --fm_tol), the plan and
    every pass are v4's (v5 with frame-major off), and the shapes are checked in every batch against the probe's.
  The json records extractor v6 and frame_major.plan.

Usage: bl_video_gram_v6.py --model M --layers L1,L2 --rows R.csv --vid_root DIR --out_dir OUT [--feat_dir D]
       [--profile N] [--fp32] [--gram_tile R [--gram_dev cuda|cpu]] [--dec_threads K] [--no_fm] [--fm_tol X]
"""
import argparse
import atexit
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

BBS_ROOT = os.environ.get('BBS_ROOT', '/ccn2/u/thekej/BBScore_gdtfix_main')
sys.path.insert(0, BBS_ROOT)

import cv2  # noqa: E402
cv2.setNumThreads(1)  # before any image is touched (forked workers deadlocked otherwise)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--layers', required=True, help='comma-separated, as in the 803 list')
ap.add_argument('--rows', required=True)
ap.add_argument('--vid_root', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--feat_dir', default='', help='local disk for the features (default $L_SCRATCH_JOB or TMPDIR)')
ap.add_argument('--disk_budget_gb', type=float, default=0.0, help='0 = 80%% of the free space on feat_dir')
ap.add_argument('--frames', type=int, default=40)
ap.add_argument('--profile', type=int, default=0, help='N > 0: N batches, report sizes and speed, exit')
ap.add_argument('--load_batch', type=int, default=32)
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--fwd_chunk', type=int, default=8, help='forward in chunks of N videos (memory only)')
ap.add_argument('--gram_cols', type=int, default=65536)
ap.add_argument('--io_threads', type=int, default=8)
ap.add_argument('--no_pin', action='store_true')
ap.add_argument('--fp32', action='store_true', help='v2: float32 model and input, no autocast, relative LayerNorm eps')
ap.add_argument('--gram_tile', type=int, default=0, help='v4: rows per Gram tile; 0 = v3 whole-block product')
ap.add_argument('--gram_dev', default='cuda', choices=['cuda', 'cpu'], help='v4 (with --gram_tile): where G lives')
ap.add_argument('--dec_threads', type=int, default=0, help='v4: decord decoder threads; 0 = decord default (v3)')
ap.add_argument('--no_fm', action='store_true', help='v5: no frame-major passes (every pass is v4\'s)')
ap.add_argument('--fm_tol', type=float, default=1e-3, help='v5: largest probe difference that allows frame-major')
args = ap.parse_args()
if args.gram_dev == 'cpu' and not args.gram_tile:
    raise SystemExit('--gram_dev cpu needs --gram_tile R > 0')
BF16_MODELS = {'TAU', 'dfm', 'dfm_lstm'}  # v3: always bfloat16 autocast (header)
BF16 = args.model in BF16_MODELS
if BF16 and args.fp32:
    raise SystemExit(f'{args.model} runs in bfloat16 autocast (v3 BF16_MODELS); --fp32 is not allowed for it')
AC_DTYPE = torch.bfloat16 if BF16 else torch.float16  # float16 = what v2's autocast('cuda') used by default
PRECISION = dict(precision='fp32: model and input float32, autocast off, TF32 off',
                 ln_eps='relative: 1e-8 x the video\'s mean row variance') if args.fp32 else \
    dict(precision='bf16 autocast (model as its wrapper sets it)', ln_eps='absolute: 1e-8') if BF16 else \
    dict(precision='fp16 autocast (model as its wrapper sets it)', ln_eps='absolute: 1e-8')


def safe(s):
    return re.sub(r'[^A-Za-z0-9._-]', '_', s)


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}] ' + ' '.join(str(x) for x in a), flush=True)


def out_base(l):
    return os.path.join(args.out_dir, safe(f'{args.model}__{l}'))


def atomic(path, write, mode='w'):
    tmp = path + '.tmp'
    with open(tmp, mode) as fh:
        write(fh)
    os.replace(tmp, path)


os.makedirs(args.out_dir, exist_ok=True)
rows = pd.read_csv(os.path.abspath(args.rows), keep_default_na=False)
assert (rows['row'].values == np.arange(len(rows))).all()
ROWS_MD5 = hashlib.md5(open(os.path.abspath(args.rows), 'rb').read()).hexdigest()
VID_ROOT = os.path.abspath(args.vid_root)
PATHS = [str(p) for p in rows['path']]
N = len(PATHS)
LAYERS = [l for l in args.layers.split(',') if args.profile or not os.path.exists(out_base(l) + '.json')]
if not LAYERS:
    log('every layer is done; nothing to do')
    sys.exit(0)
SCRIPT = os.path.abspath(__file__)
SCRIPT_MD5 = hashlib.md5(open(SCRIPT, 'rb').read()).hexdigest()
OUT_DIR = os.path.abspath(args.out_dir)
args.out_dir = OUT_DIR

os.chdir(BBS_ROOT)
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Subset  # noqa: E402
import decord  # noqa: E402
from models import get_model_class_and_id  # noqa: E402
from extractor_wrapper_online import OnlineFeatureExtractor  # noqa: E402
from data.utils import custom_collate  # noqa: E402
torch.backends.cudnn.benchmark = False  # BBScore turns it on; its search stalled first batches
torch.backends.cuda.matmul.allow_tf32 = False  # the Gram is an fp32 product
torch.backends.cudnn.allow_tf32 = False
dev = 'cuda'

FEAT_DIR = args.feat_dir or os.environ.get('L_SCRATCH_JOB') or os.environ.get('TMPDIR') or '/tmp'
FEAT_DIR = os.path.join(FEAT_DIR, f'bl_feat_{safe(args.model)}_{os.getpid()}')
os.makedirs(FEAT_DIR, exist_ok=True)
atexit.register(shutil.rmtree, FEAT_DIR, True)
free_gb = shutil.disk_usage(FEAT_DIR).free / 2**30
BUDGET = (args.disk_budget_gb or 0.8 * free_gb) * 2**30
try:
    COMMIT = subprocess.run(['git', '-C', BBS_ROOT, '--no-optional-locks', 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
except Exception:  # noqa: BLE001
    COMMIT = ''
cfg = dict(vars(args), bbs_root=BBS_ROOT, bbs_commit=COMMIT, host=socket.gethostname(),
           gpu=torch.cuda.get_device_name(0), torch=torch.__version__, script=SCRIPT, script_md5=SCRIPT_MD5,
           rows_md5=ROWS_MD5, n_rows=N, feat_free_gb=free_gb, budget_gb=BUDGET / 2**30, todo=LAYERS,
           start=time.strftime('%Y-%m-%d %H:%M:%S'))
log('config', json.dumps(cfg))


# ---- model: one forward, every asked layer (phys_scale_v5.py, unchanged) -----------------------------------------
class GPUFeatureExtractor(OnlineFeatureExtractor):
    """The old extractor without the CPU round trip for plain tensor outputs."""

    def _process_sequence_features(self, features_list):
        feats = [f[0] if isinstance(f, tuple) else f for f in features_list]
        if self.sequence_mode != 'all' or not all(isinstance(f, torch.Tensor) for f in feats):
            return super()._process_sequence_features(features_list)
        self.features_hook_output = []
        return torch.stack(feats, dim=1)


class MultiExtractor:
    """One GPUFeatureExtractor per layer (each registers its own hook and buffer); one forward fills them all."""

    def __init__(self, model, layers, inst):
        self.model = model
        self.static = inst.static
        self.subs = [GPUFeatureExtractor(model, l, device=dev, postprocess_fn=inst.postprocess_fn,
                                         static=inst.static, sequence_mode='all') for l in layers]

    def extract(self, inputs):
        B_original = T_original = None
        if self.static and inputs.ndim >= 5:
            B_original, T_original = inputs.shape[0], inputs.shape[1]
            inputs = inputs.reshape(-1, *inputs.shape[2:])
        for e in self.subs:
            e.features_hook_output = []
        if isinstance(inputs, torch.Tensor):
            inputs = inputs.to(dev)
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=AC_DTYPE, enabled=not args.fp32):
            self.model(inputs)  # every hook fires
        outs = []
        for e in self.subs:
            if not e.features_hook_output:
                raise RuntimeError(f'No features were captured by the hook ({e.layer_name}).')
            fv = e._process_sequence_features(e.features_hook_output)
            if fv is None:
                raise RuntimeError('Feature processing resulted in None.')
            if self.static and B_original is not None:
                if fv.ndim == 3 and fv.shape[1] > 1:
                    if not e._has_printed_static_warning:
                        print(f'{e.layer_name}: static model with T_hook > 1, averaging over T_hook:', fv.shape)
                        e._has_printed_static_warning = True
                    fv = fv.mean(dim=1)
                fv = fv.reshape(B_original, T_original, -1)
            if e.postprocess_fn:
                try:
                    processed = e.postprocess_fn(fv)
                    if isinstance(processed, torch.Tensor):
                        fv = processed
                    else:
                        fv = torch.from_numpy(processed).to(dev)
                except (TypeError, AttributeError):
                    processed = e.postprocess_fn(fv.cpu().numpy())
                    if isinstance(processed, np.ndarray):
                        fv = torch.from_numpy(processed).to(dev)
                    else:
                        fv = processed.to(dev)
            outs.append(fv.detach())
        return outs


def to_dev(x):
    return x if isinstance(x, dict) else x.to(dev)


def batch_len(x):
    return len(next(iter(x.values()))) if isinstance(x, dict) else x.shape[0]


def take(x, i, j):
    return {k: v[i:j] for k, v in x.items()} if isinstance(x, dict) else x[i:j]


ROW_VAR = {}  # --fp32: layer index -> per-video mean row variance (first pass only)


def norm(f, li=None, record=False):
    f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e6, neginf=-1e6)
    if args.fp32:
        # relative eps (header, v2): scale each video to mean row variance 1, then the same LayerNorm
        mv = f.var(dim=-1, unbiased=False).reshape(f.shape[0], -1).mean(dim=1)
        s = torch.where(mv > 0, mv.rsqrt(), torch.ones_like(mv))
        f = f * s.reshape(-1, *([1] * (f.ndim - 1)))
        if record:
            ROW_VAR.setdefault(li, []).append(mv.double().cpu().numpy())
    return F.layer_norm(f, (f.shape[-1],), eps=1e-8).half()


def to_fp32(x):
    if isinstance(x, dict):
        return {k: to_fp32(v) for k, v in x.items()}
    return x.float() if torch.is_tensor(x) and x.is_floating_point() else x


def row_var_summary(li):
    if li not in ROW_VAR:
        return None
    v = np.concatenate(ROW_VAR[li])
    q = np.quantile(v, [0, 0.05, 0.5, 0.95, 1])
    return dict(n_videos=int(v.size), n_zero=int((v == 0).sum()), min=float(q[0]), q05=float(q[1]),
                median=float(q[2]), q95=float(q[3]), max=float(q[4]),
                v1_eps_over_median=float(1e-8 / q[2]) if q[2] > 0 else None)


def count_nonfinite(o):
    return torch.stack([torch.isnan(o).sum(), torch.isposinf(o).sum(), torch.isneginf(o).sum()])


def nonfinite_dict(c):
    return dict(zip(('nan', 'posinf', 'neginf'), (int(v) for v in c.cpu())))


class Videos(Dataset):
    """One item per row: --frames frames spread evenly over the clip, through the model's preprocess_fn.
    v5: sel = positions in that frame list; all --frames frames are still decoded, only sel go through preprocess_fn."""

    def __init__(self, paths, preprocess, sel=None):
        self.paths, self.preprocess, self.sel = paths, preprocess, sel

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        decord.bridge.set_bridge('torch')
        vr = decord.VideoReader(os.path.join(VID_ROOT, self.paths[i]), ctx=decord.cpu(0), num_threads=args.dec_threads)
        idxs = np.round(np.linspace(0, len(vr) - 1, args.frames)).astype(int).tolist()
        fr = vr.get_batch(idxs)
        if self.sel is None:
            frames = [Image.fromarray(f.numpy()) for f in fr]
        else:
            frames = [Image.fromarray(fr[k].numpy()) for k in self.sel]
        return self.preprocess(frames), i


def pwrite_all(fd, buf, off):
    mv = memoryview(buf).cast('B')
    k = 0
    while k < len(mv):
        k += os.pwrite(fd, mv[k:], off + k)


def pread_block(fd, off, n, w):
    buf = np.empty((n, w), dtype=np.float16)
    mv = memoryview(buf).cast('B')
    k = 0
    while k < len(mv):
        got = os.preadv(fd, [mv[k:]], off + k)
        if got == 0:
            raise RuntimeError(f'short read at {off + k}')
        k += got
    return buf


def make_plan(P, n, budget):
    """Blocks of every layer in layer and column order, packed into passes that fit the budget."""
    passes, cur, used = [], [], 0
    for li, p in enumerate(P):
        for c0 in range(0, p, args.gram_cols):
            c1 = min(c0 + args.gram_cols, p)
            b = n * (c1 - c0) * 2
            if b > budget:
                raise RuntimeError(f'one block needs {b / 2**30:.1f} GB, budget {budget / 2**30:.1f} GB')
            if cur and used + b > budget:
                passes.append(cur)
                cur, used = [], 0
            cur.append((li, c0, c1))
            used += b
    passes.append(cur)
    return passes


def make_plan_global(D, n, budget):
    """v6 (header): the columns of every layer in one frame-major order (frame 0 of each layer, then frame 1, ...),
    cut every budget bytes into passes; within a pass each layer's columns are one range a..b, cut into blocks of
    gram_cols from a. D = the per-frame width of each layer. Returns v5's plan form: per pass, (layer, c0, c1) blocks."""
    cap = int(budget // (n * 2))  # columns per pass
    if cap < 1:
        raise RuntimeError(f'budget {budget / 2**30:.3f} GB holds no column of {n} rows')
    rng, cur, used = [], {}, 0
    for t in range(args.frames):
        for li, d in enumerate(D):
            a, b = t * d, (t + 1) * d
            while a < b:
                w = min(b - a, cap - used)
                if li in cur:
                    if cur[li][1] != a:
                        raise RuntimeError(f'plan: layer {li} columns not contiguous in a pass ({cur[li]} then {a})')
                    cur[li][1] = a + w
                else:
                    cur[li] = [a, a + w]
                a += w
                used += w
                if used == cap:
                    rng.append(cur)
                    cur, used = {}, 0
    if cur:
        rng.append(cur)
    plan_ = []
    for r in rng:
        bl = []
        for li in sorted(r):
            a, b = r[li]
            bl.extend((li, c0, min(c0 + args.gram_cols, b)) for c0 in range(a, b, args.gram_cols))
        plan_.append(bl)
    end = [0] * len(D)  # every layer's blocks, over all passes, must tile 0..frames x D in order
    for bl_ in plan_:
        for lj, c0, c1 in bl_:
            if c0 != end[lj] or c1 <= c0:
                raise RuntimeError(f'plan: layer {lj} block {c0}-{c1} after column {end[lj]}')
            end[lj] = c1
    if end != [args.frames * d for d in D]:
        raise RuntimeError(f'plan covers {end} columns, want {[args.frames * d for d in D]}')
    return plan_


def save(l, G, finfo):
    if not np.isfinite(G).all():
        raise RuntimeError(f'{l}: the Gram has {int((~np.isfinite(G)).sum())} non-finite entries; nothing written')
    b = out_base(l)
    atomic(b + '.npy', lambda fh: np.save(fh, G), 'wb')
    side = dict(model_identifier=args.model, layer_name=l, n_rows=N, rows_md5=ROWS_MD5, frames=args.frames,
                n_features_flat=finfo['P'], n_nonfinite=int(sum(finfo['nonfinite'].values())),
                gram='raw float64: not centred, not scaled', gram_cols=args.gram_cols, finfo=finfo,
                script_md5=SCRIPT_MD5, bbscore_commit=COMMIT, host=socket.gethostname(),
                extractor='bl_video_gram.py v6', gram_tile=args.gram_tile, dec_threads=args.dec_threads,
                gram_dev=args.gram_dev if args.gram_tile else 'cuda (v3 whole-block product)',
                frame_major=json.loads(json.dumps(FMI)), **PRECISION)
    atomic(b + '.json', lambda fh: json.dump(side, fh, indent=1))
    log(f'saved {b}.npy')


def add_block_tiled(G, buf):
    """v4: G += block @ block.T, tile by tile (header). G is a float64 card tensor or a float64 numpy array."""
    R = args.gram_tile
    xh = torch.from_numpy(buf).to(dev)  # float16 block, N x w, on the card
    for j0 in range(0, n, R):
        j1 = min(j0 + R, n)
        b = xh[j0:j1].float()
        for i0 in range(0, n, R):
            i1 = min(i0 + R, n)
            p = xh[i0:i1].float() @ b.T  # float32 product, TF32 off
            if isinstance(G, np.ndarray):
                G[i0:i1, j0:j1] += p.cpu().numpy()  # float32 -> float64, then add (numpy)
            else:
                G[i0:i1, j0:j1] += p  # in-place float64 add of the float32 product (as .double() then add)
            del p
        del b
    del xh


# ---- model, then the passes (phys_scale_v5.py extract_family, the family replaced by the rows) -------------------
t = time.time()
cls, mid = get_model_class_and_id(args.model)
inst = cls()
model = inst.get_model(mid)
compiled = hasattr(model, '_orig_mod')
if compiled:
    model = model._orig_mod
if args.fp32:
    model = model.float()
    bad = [(k, str(v.dtype)) for k, v in list(model.named_parameters()) + list(model.named_buffers())
           if v.is_floating_point() and v.dtype != torch.float32]
    if bad:
        raise SystemExit(f'--fp32: {len(bad)} floating tensors are not float32 after .float(), e.g. {bad[:3]}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    log(f'--fp32: model float32 ({sum(1 for v in model.parameters() if v.is_floating_point())} floating parameters), '
        'inputs cast to float32, autocast off, TF32 off')
if BF16:
    dts = sorted({str(v.dtype) for v in list(model.parameters()) + list(model.buffers()) if v.is_floating_point()})
    log(f'v3 bf16: autocast bfloat16 for {args.model}; floating parameter/buffer dtypes {dts}')
MX = MultiExtractor(model, [l.replace('_orig_mod.', '') for l in LAYERS], inst)
log(f'model {args.model} compiled={compiled} static={inst.static} load {time.time() - t:.1f}s; '
    f'hooked {[e.layer_name for e in MX.subs]}; {N} videos, {args.frames} frames each')

def pass_frames(blocks):
    """v5: the frames (sorted) a pass's blocks touch. A layer's blocks in one pass are one column range a..b."""
    fr = set()
    for li in sorted({it[0] for it in blocks}):
        cols = [(c0, c1) for (lj, c0, c1) in blocks if lj == li]
        D = shapes[li][1]
        fr.update(range(cols[0][0] // D, (cols[-1][1] - 1) // D + 1))
    return sorted(fr)


def fm_chunk(nf):
    """v5: videos per forward when nf frames of each go through (pass 0's frames per forward); 0 = whole batch."""
    return max(1, (args.fwd_chunk * args.frames) // nf) if args.fwd_chunk else 0


FMI = dict(on=False, why='not decided', plan='v4', ds_subset=False, probe_rel=None, probe=None, frames_per_pass=None)


def fm_decide(x, fl, D, plan4):
    """v6 (header): (why not, None) or ('', the global frame-major plan). x = the probe batch on the card, fl = the
    features of its first --fwd_chunk videos (every frame). Sets FMI's probe entries and ds_subset."""
    if args.no_fm:
        return 'off (--no_fm)', None
    if len(plan4) < 2:
        return 'one pass', None
    if not inst.static:
        return 'model not static', None
    if args.fp32:
        return '--fp32', None
    if not (torch.is_tensor(x) and x.ndim == 5 and x.shape[1] == args.frames):
        return f'batch is not one (B, {args.frames}, ...) tensor', None
    if not all(len(s) == 2 and s[0] == args.frames for s in shapes):
        return f'a layer feature is not ({args.frames}, D): {shapes}', None
    pg = make_plan_global(D, n, BUDGET)
    sels = []
    for bl in pg:
        s = pass_frames(bl)
        if s not in sels:
            sels.append(s)
    c0 = fl[0].shape[0]
    rel = [0.0] * len(LAYERS)
    vpf = []
    for sel in sels:  # every pass's frames, in a batch the size that pass will use
        c1 = min(fm_chunk(len(sel)) or x.shape[0], x.shape[0])
        vpf.append(int(c1))
        outs = MX.extract(x[:c1][:, sel])
        for li, o in enumerate(outs):
            f = norm(o).reshape(o.shape[0], len(sel), D[li])[:c0].float()
            ref = fl[li].reshape(c0, args.frames, D[li])[:, sel].float()
            rel[li] = max(rel[li], float((f - ref).norm() / ref.norm().clamp_min(1e-30)))
            del f, ref
        del outs
    FMI['probe_rel'] = dict(zip(LAYERS, rel))
    FMI['probe'] = dict(passes=len(pg), frame_sets=len(sels), frames_forwarded=sum(len(s) for s in sels),
                        videos_compared=int(c0), videos_per_forward=sorted(set(vpf)))
    if not all(r <= args.fm_tol for r in rel):
        return f'probe difference {max(rel):.2e} > {args.fm_tol:g}', None
    ok = []
    ds_full = Videos(PATHS, inst.preprocess_fn)
    for i in sorted({0, N // 2, N - 1}):
        a = ds_full[i][0]
        for sel in sels:
            b = Videos(PATHS, inst.preprocess_fn, sel)[i][0]
            ok.append(bool(torch.is_tensor(a) and torch.is_tensor(b) and a.shape[0] == args.frames
                           and b.shape[0] == len(sel) and torch.equal(a[sel], b)))
    FMI['ds_subset'] = all(ok)
    FMI['ds_subset_checked'] = len(ok)
    return '', pg


n = N
plan = None
shapes = [None] * len(LAYERS)
Gs = {}
pool = ThreadPoolExecutor(args.io_threads)
NONSUM = [torch.zeros(3, dtype=torch.long, device=dev) for _ in LAYERS]  # v6: frame-major non-finite counts, summed
if not args.profile:
    # v6 probe batch (header): the first --load_batch videos, every frame, the loop's loader settings except pinning
    t = time.time()
    pl = DataLoader(Subset(Videos(PATHS, inst.preprocess_fn), range(min(args.load_batch, N))),
                    batch_size=args.load_batch, shuffle=False, num_workers=args.workers, pin_memory=False,
                    collate_fn=custom_collate)
    x0, _ = next(iter(pl))
    del pl
    x0 = to_dev(x0)
    if args.fp32:
        x0 = to_fp32(x0)
    c0_ = args.fwd_chunk or batch_len(x0)
    fl0 = []
    for li, o in enumerate(MX.extract(take(x0, 0, min(c0_, batch_len(x0))))):
        f = norm(o)
        if f.ndim > 3:
            raise RuntimeError(f'{LAYERS[li]}: feature shape {tuple(f.shape)}, want (B, D) or (B, T, D)')
        shapes[li] = tuple(f.shape[1:])
        fl0.append(f.reshape(f.shape[0], -1))
    P = [int(np.prod(s)) for s in shapes]
    plan = make_plan(P, n, BUDGET)
    tot = sum(P) * n * 2 / 2**30
    log('; '.join(f'{l} {s} P {p:,}' for l, s, p in zip(LAYERS, shapes, P)))
    log(f'features {tot:.1f} GB in all, budget {BUDGET / 2**30:.1f} GB -> {len(plan)} video pass(es) (v4 plan)')
    why, pg = fm_decide(x0, fl0, [s[-1] if s else 1 for s in shapes], plan)
    if not why:
        plan = pg
    FMI.update(on=not why, why=why or 'on', plan='v6 global frame-major' if not why else 'v4',
               frames_per_pass=[] if not why else None)
    log(f'v6 frame-major: {FMI["why"]}; plan {FMI["plan"]}, {len(plan)} pass(es)'
        + (f', frames {[(lambda s: (s[0], s[-1]))(pass_frames(b)) for b in plan]}' if not why else '')
        + f'; probe {json.dumps(FMI["probe"])} relative differences {json.dumps(FMI["probe_rel"])}; preprocess on '
        f'the needed frames only: {FMI["ds_subset"]}; probe {time.time() - t:.0f}s')
    del x0, fl0
    torch.cuda.empty_cache()
ip = 0
while plan is None or ip < len(plan):
    sel = pass_frames(plan[ip]) if FMI['on'] else None  # v6: this pass's frames, pass 0 too (None = every frame)
    pos = {t: k for k, t in enumerate(sel)} if sel is not None else None
    if sel is not None:
        FMI['frames_per_pass'].append(len(sel))
        log(f'pass {ip}: frame-major, frames {sel[0]}-{sel[-1]} ({len(sel)} of {args.frames}), '
            f'{fm_chunk(len(sel)) or "all"} videos per forward, preprocess on these frames only: {FMI["ds_subset"]}')
    ds_sel = sel if sel is not None and FMI['ds_subset'] else None
    loader = DataLoader(Videos(PATHS, inst.preprocess_fn, ds_sel), batch_size=args.load_batch, shuffle=False,
                        num_workers=args.workers, pin_memory=not args.no_pin, collate_fn=custom_collate,
                        persistent_workers=False, prefetch_factor=2 if args.workers else None)
    files = {}  # li -> dict(fd, path, a, b, a0, blocks=[(c0, c1, off)]); v6: opened before the pass (plan known)
    if plan is not None:
        for li in sorted({it[0] for it in plan[ip]}):
            bl = [(c0, c1) for (lj, c0, c1) in plan[ip] if lj == li]
            off, blocks = 0, []
            for c0, c1 in bl:
                blocks.append((c0, c1, off))
                off += n * (c1 - c0) * 2
            a = bl[0][0]
            if sel is None:
                a0 = a
            else:  # v5: column t x D + u of the layer sits at pos[t] x D + u of this pass's shorter row
                D = shapes[li][1]
                ta = a // D
                a0 = pos[ta] * D + a - ta * D
            fp = os.path.join(FEAT_DIR, f'l{li}_p{ip}.bin')
            fd = os.open(fp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            files[li] = dict(fd=fd, path=fp, a=a, b=bl[-1][1], a0=a0, blocks=blocks)
    pending = []
    torch.cuda.reset_peak_memory_stats()
    nonfin = [torch.zeros(3, dtype=torch.long, device=dev) for _ in LAYERS]
    t_pass = time.time()
    t_first = n_first = None
    n_done = 0
    for bi, (x, idx) in enumerate(loader):
        idx = np.asarray(idx)
        i0 = int(idx[0])
        if not np.array_equal(idx, np.arange(i0, i0 + len(idx))):
            raise RuntimeError('loader rows are not in order')
        tb = time.time()
        x = to_dev(x)
        if args.fp32:
            x = to_fp32(x)
        if sel is not None:
            if not FMI['ds_subset']:
                x = x[:, sel]
            if x.shape[1] != len(sel):
                raise RuntimeError(f'pass {ip}: batch has {x.shape[1]} frames, want {len(sel)}')
        B = batch_len(x)
        c = (fm_chunk(len(sel)) if sel is not None else args.fwd_chunk) or B
        for j0 in range(0, B, c):
            outs = MX.extract(take(x, j0, min(j0 + c, B)))
            fl = []
            for li, o in enumerate(outs):
                if sel is None:
                    nonfin[li] += count_nonfinite(o)
                elif li in files:  # v6: only the columns this pass keeps (each column counted once over the passes)
                    fv = files[li]
                    nonfin[li] += count_nonfinite(o.reshape(o.shape[0], -1)[:, fv['a0']:fv['a0'] + fv['b'] - fv['a']])
                f = norm(o, li, record=ip == 0)
                if f.ndim > 3:
                    raise RuntimeError(f'{LAYERS[li]}: feature shape {tuple(f.shape)}, want (B, D) or (B, T, D)')
                if shapes[li] is None:
                    shapes[li] = tuple(f.shape[1:])
                elif sel is not None and tuple(f.shape[1:]) != (len(sel), shapes[li][1]):
                    raise RuntimeError(f'{LAYERS[li]}: frame-major feature shape {tuple(f.shape[1:])}, '
                                       f'want {(len(sel), shapes[li][1])}')
                elif sel is None and tuple(f.shape[1:]) != shapes[li]:
                    raise RuntimeError(f'{LAYERS[li]}: feature shape {tuple(f.shape[1:])}, want {shapes[li]} '
                                       '(the probe batch\'s)')
                fl.append(f.reshape(f.shape[0], -1))
            del outs
            if args.profile:
                continue
            r0 = i0 + j0
            for li, fv in files.items():
                seg = fl[li][:, fv['a0']:fv['a0'] + fv['b'] - fv['a']].cpu().numpy()
                for c0, c1, off in fv['blocks']:
                    w = c1 - c0
                    buf = np.ascontiguousarray(seg[:, c0 - fv['a']:c1 - fv['a']])
                    pending.append(pool.submit(pwrite_all, fv['fd'], buf, off + r0 * w * 2))
            del fl
            while len(pending) > 4 * args.io_threads:
                pending.pop(0).result()
        n_done += len(idx)
        el = time.time() - t_pass
        if bi == 0:
            t_first, n_first = el, n_done
        if args.profile or bi % 20 == 0:
            log(f'pass {ip}: batch {bi} videos {n_done}/{n} {time.time() - tb:.2f}s elapsed {el:.0f}s '
                f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
        if args.profile and bi + 1 >= args.profile:
            break
    for fu in pending:
        fu.result()
    el = time.time() - t_pass
    rate = (el - t_first) / (n_done - n_first) if n_done > n_first else el / max(n_done, 1)
    if args.profile:
        P = [int(np.prod(s)) for s in shapes]
        log('profile', json.dumps(dict(n_videos=n, shapes=shapes, P=P, gb=[n * p * 2 / 2**30 for p in P],
                                       s_per_video=rate, peak_fwd_gb=torch.cuda.max_memory_allocated() / 2**30,
                                       videos_run=n_done, nonfinite=[nonfinite_dict(c_) for c_ in nonfin])))
        sys.exit(0)
    if n_done != n:
        raise RuntimeError(f'pass {ip}: {n_done} of {n} videos came out of the loader')
    log(f'pass {ip}: {n_done} videos in {el:.0f}s ({rate:.3f} s/video after the first batch); raw output non-finite '
        f'(nan, +inf, -inf){" on the columns of this pass" if sel is not None else ""}: '
        + '; '.join(f'{LAYERS[li]} {tuple(nonfinite_dict(c_).values())}' for li, c_ in enumerate(nonfin)))
    if FMI['on']:
        for li in files:
            NONSUM[li] += nonfin[li]
        FMI.setdefault('pass_s', []).append(round(el, 1))
    # Gram: this pass's blocks of each layer, in column order, added to what earlier passes gave
    for li, fv in files.items():
        t = time.time()
        torch.cuda.empty_cache()
        if args.gram_tile and args.gram_dev == 'cpu':
            G = Gs.pop(li) if li in Gs else np.zeros((n, n), dtype=np.float64)
        else:
            G = torch.from_numpy(Gs.pop(li)).to(dev) if li in Gs else torch.zeros((n, n), dtype=torch.float64, device=dev)
        with ThreadPoolExecutor(1) as rd:
            bl = fv['blocks']
            fut = rd.submit(pread_block, fv['fd'], bl[0][2], n, bl[0][1] - bl[0][0])
            for kb in range(len(bl)):
                buf = fut.result()
                if kb + 1 < len(bl):
                    fut = rd.submit(pread_block, fv['fd'], bl[kb + 1][2], n, bl[kb + 1][1] - bl[kb + 1][0])
                if args.gram_tile:
                    add_block_tiled(G, buf)
                    del buf
                else:
                    xc = torch.from_numpy(buf).to(dev).float()
                    G += (xc @ xc.T).double()
                    del xc, buf
        os.close(fv['fd'])
        os.remove(fv['path'])
        P_li = int(np.prod(shapes[li]))
        log(f'pass {ip}: {LAYERS[li]} columns {fv["a"]:,}-{fv["b"]:,} of {P_li:,} into the Gram in {time.time() - t:.0f}s'
            f' (card peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)')
        Gh = G if isinstance(G, np.ndarray) else G.cpu().numpy()
        if fv['b'] < P_li:
            Gs[li] = Gh
            del G, Gh
            continue
        save(LAYERS[li], Gh, dict(
            shape=list(shapes[li]), P=P_li, n_videos=n, passes=len(plan), pass_s=el, s_per_video=rate,
            peak_fwd_gb=torch.cuda.max_memory_allocated() / 2**30,
            nonfinite=nonfinite_dict(NONSUM[li] if FMI['on'] else nonfin[li]),
            row_var=row_var_summary(li)))
        del G, Gh
    ip += 1
pool.shutdown()
log('all layers done')
