#!/usr/bin/env python3
"""Physion at scale (2026-11-07): ridge readouts for several layers of one model from one video pass.

The user (2026-11-07): "okay for placement we do blurred from now on. let's aim to do the 803
layers on this and on imagenet", then chose: ridge only, features on the job-local disk,
Sherlock owners.

Kept from phys_pilot.py (method R), so every number is made the same way:
  - the 8 benchmarks' old train/test stimulus classes, the distinct videos of a family in the
    same order, robust_train_val_split(train set, 0.1, seed 42);
  - the extractor path: each model's preprocess_fn / postprocess_fn / static flag, sequence_mode
    'all', autocast fp16, inference mode, forward in chunks of --fwd_chunk videos;
  - nan_to_num, LayerNorm over the last dimension (fp32, eps 1e-8, no affine), cast to fp16,
    flattened T x D per video;
  - the dual-form ridge: Gram from fp32 products of 65,536-column chunks summed in float64 in
    column order, kernel centring with the 90% train mean, float64 eigh, alpha = lam * mean
    diagonal, lam = 10^(-6..4) in steps of 0.5, picked by val accuracy (ties to the larger alpha);
  - the old metric classes and scores.

What changes:
  - one video pass records every asked layer: one forward hook per layer and one forward per
    chunk, then each layer's output goes through the old extractor's own per-layer steps
    (tuple -> [0], the HMAX list case, stack over hook calls; static models: mean over hook calls
    when there are several, reshape to (B, T, -1); postprocess_fn);
  - features go to files on a local disk (--feat_dir; on Sherlock the job-local $L_SCRATCH_JOB,
    wiped at job end), stored block by block (one block = one Gram chunk of 65,536 columns), so
    each Gram chunk is one read. When the disk cannot hold every layer's features of a family,
    the blocks are split over several video passes; each layer's Gram still adds the same chunks
    in the same order;
  - placement: the reported ridge ('ridge') is fit to the blurred targets, a Gaussian patch of
    sigma 1 cell around the true cell (the soft arm of phys_pilot.py; the user, 2026-11-07: "for
    placement we do blurred from now on"); the plain one-hot ridge is kept beside it
    ('ridge_plain'). Both use the same eigendecomposition. Contact: 'ridge' as before;
  - results are written per layer x family (results_<family>.csv last, by rename), so a rerun
    skips what is done; DONE and results.csv once every family of a layer is done.

v2 (2026-11-08, phys_scale_v2.py): + --no_pin (DataLoader pin_memory off). On the lab nodes, 7 of ~22 runs
crashed with "CUDA error: invalid argument" in the DataLoader pin-memory thread (node3/4/6, at random batches;
cause unknown). Pinning only changes how a batch is copied to the GPU (to_dev is a blocking .to(dev)), not
any value. Everything else is phys_scale.py v1 (md5 ce615979).

v3 (2026-11-09, phys_scale_v3.py): v2 + a CPU fallback for the eigendecomposition. On the lab, TAU hid.enc.5 stopped
with "linalg.eigh: The algorithm failed to converge" in the float64 GPU eigh of the centred train kernel. When the
GPU eigh raises, the same centred kernel goes to numpy's float64 eigh (LAPACK) on the CPU, after a log line with
the kernel's size, finiteness, trace and largest entry. Layers whose GPU eigh converges are untouched. Everything
else is v2 (md5 461dec43).

v4 (2026-11-09, phys_scale_v4.py): v3 + two fixes after TAU hid.enc.5 came out all NaN under v3, which still wrote its
results and DONE (the CPU eigh of a NaN kernel returns NaN without raising). (1) The clean-up step now runs in fp32:
under autocast a layer's output is fp16, where the replacement value 1e6 for +-inf is itself out of range (fp16 max
65504), so nan_to_num left inf in place and the LayerNorm turned the whole frame into NaN. Converting to fp32 first
gives the intended +-1e6. Features of a layer with no inf in its output are bit-identical to v3 (fp16 -> fp32 is
exact, NaN -> 0 is the same either way). (2) The run stops, with no results and no DONE for that layer and family,
when the Gram or its eigendecomposition is not finite. Also logged: the count of NaN, +inf and -inf values in each
layer's raw output per video pass (in feat_info and in --profile). Everything else is v3 (md5 451277a7).

Usage: phys_scale.py --model M --layers L1,L2 --out_root R --feat_dir D [--fwd_chunk 8]
       [--disk_budget_gb G] [--gram_dir GD] [--profile N]
"""
import argparse
import atexit
import hashlib
import json
import os
import re
import shutil
import socket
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
ap.add_argument('--out_root', required=True, help='one folder per layer: <out_root>/<model>__<layer>')
ap.add_argument('--feat_dir', default='', help='local disk for the features (default $L_SCRATCH_JOB or TMPDIR)')
ap.add_argument('--disk_budget_gb', type=float, default=0.0, help='0 = 80%% of the free space on feat_dir')
ap.add_argument('--gram_dir', default='', help='if set, each Gram is saved here and reused by a rerun')
ap.add_argument('--families', default='Detection,Prediction')
ap.add_argument('--kinds', default='Contact,IntraContact,Placement,IntraPlacement')
ap.add_argument('--profile', type=int, default=0, help='N > 0: N batches per family, report sizes and speed, exit')
ap.add_argument('--load_batch', type=int, default=32, help='videos per DataLoader batch (old: 32)')
ap.add_argument('--workers', type=int, default=16)
ap.add_argument('--fwd_chunk', type=int, default=0, help='forward in chunks of N videos (memory only)')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--gram_cols', type=int, default=65536)
ap.add_argument('--soft_sigma', type=float, default=1.0, help='placement: blurred target width in cells')
ap.add_argument('--no_plain', action='store_true', help='placement: skip the one-hot side column')
ap.add_argument('--io_threads', type=int, default=8)
ap.add_argument('--no_pin', action='store_true', help='DataLoader pin_memory off (v2; lab pin-thread crashes)')
args = ap.parse_args()


def safe(s):
    return re.sub(r'[^A-Za-z0-9._-]', '_', s)


LAYERS = args.layers.split(',')
FAMILIES = args.families.split(',')
KINDS = args.kinds.split(',')
OUT_ROOT = os.path.abspath(args.out_root)
LDIR = {l: os.path.join(OUT_ROOT, safe(f'{args.model}__{l}')) for l in LAYERS}
RUN_DIR = os.path.join(OUT_ROOT, '_profile' if args.profile else '_runs', safe(args.model))
os.makedirs(RUN_DIR, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M%S')
LOG = open(os.path.join(RUN_DIR, f'log_{STAMP}.txt'), 'a')


def log(*a):
    s = f'[{time.strftime("%H:%M:%S")}] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def done_fam(l, fam):
    return os.path.exists(os.path.join(LDIR[l], f'results_{fam}.csv'))


def finish_layer(l):
    # results.csv and DONE once every family of the layer is in
    if all(done_fam(l, fam) for fam in FAMILIES) and not os.path.exists(os.path.join(LDIR[l], 'DONE')):
        t = pd.concat([pd.read_csv(os.path.join(LDIR[l], f'results_{fam}.csv')) for fam in FAMILIES])
        t.to_csv(os.path.join(LDIR[l], 'results.csv'), index=False)
        open(os.path.join(LDIR[l], 'DONE'), 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')


TODO = {fam: [l for l in LAYERS if not done_fam(l, fam)] for fam in FAMILIES}
if not args.profile:
    for l in LAYERS:
        finish_layer(l)
    if not any(TODO.values()):
        log('every layer x family is done; nothing to do')
        sys.exit(0)

T0 = time.time()
os.chdir(BBS_ROOT)
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
import xarray as xr  # noqa: E402
from models import get_model_class_and_id  # noqa: E402
from extractor_wrapper_online import OnlineFeatureExtractor  # noqa: E402
from benchmarks.BBS_online import robust_train_val_split  # noqa: E402
from data.utils import custom_collate  # noqa: E402
import data.PhysionDetection as PD  # noqa: E402
import data.PhysionPrediction as PP  # noqa: E402
from metrics.physion import ModelHumanCohenK, ModelHumanAccuracyChebyshev, ensure_physion_file  # noqa: E402
import faulthandler  # noqa: E402
import signal  # noqa: E402
faulthandler.register(signal.SIGUSR1, all_threads=True)
torch.backends.cudnn.benchmark = False  # BBScore turns it on; its search stalled first batches
torch.backends.cuda.matmul.allow_tf32 = False  # the ridge Gram is an fp32 product
torch.backends.cudnn.allow_tf32 = False
dev = 'cuda'
MOD = {'Detection': PD, 'Prediction': PP}

FEAT_DIR = args.feat_dir or os.environ.get('L_SCRATCH_JOB') or os.environ.get('TMPDIR') or '/tmp'
FEAT_DIR = os.path.join(FEAT_DIR, f'phys_feat_{safe(args.model)}_{os.getpid()}')
os.makedirs(FEAT_DIR, exist_ok=True)
atexit.register(shutil.rmtree, FEAT_DIR, True)  # on Sherlock the job-local disk is wiped anyway
free_gb = shutil.disk_usage(FEAT_DIR).free / 2**30
BUDGET = (args.disk_budget_gb or 0.8 * free_gb) * 2**30  # the node disk can be shared with other jobs
SCRIPT_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
cfg = dict(vars(args), bbs_root=BBS_ROOT, host=socket.gethostname(), gpu=torch.cuda.get_device_name(0),
           cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=torch.__version__,
           script=os.path.abspath(__file__), script_md5=SCRIPT_MD5, feat_dir_used=FEAT_DIR,
           feat_free_gb=free_gb, budget_gb=BUDGET / 2**30, todo=TODO, start=time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(cfg, open(os.path.join(RUN_DIR, f'config_{STAMP}.json'), 'w'), indent=1)
log('config', json.dumps(cfg))


def bench_name(kind, fam):
    return f'OnlinePhysion{kind}{fam}'


# ---- model: one forward, every asked layer -----------------------------------------------------
class GPUFeatureExtractor(OnlineFeatureExtractor):
    """The old extractor without the CPU round trip for plain tensor outputs (as phys_pilot.py)."""

    def _process_sequence_features(self, features_list):
        feats = [f[0] if isinstance(f, tuple) else f for f in features_list]
        if self.sequence_mode != 'all' or not all(isinstance(f, torch.Tensor) for f in feats):
            return super()._process_sequence_features(features_list)
        self.features_hook_output = []
        return torch.stack(feats, dim=1)


class MultiExtractor:
    """One GPUFeatureExtractor per layer (each registers its own hook and buffer); one forward fills
    them all. extract() is OnlineFeatureExtractor.extract_features_for_batch with the forward done
    once, then the same per-layer steps for each layer."""

    def __init__(self, model, layers, inst):
        self.model = model
        self.static = inst.static
        self.subs = [GPUFeatureExtractor(model, l, device=dev, postprocess_fn=inst.postprocess_fn,
                                         static=inst.static, sequence_mode='all') for l in layers]

    def extract(self, inputs, which):
        """Outputs of the layers whose positions are in `which`; the other buffers are just emptied."""
        B_original = T_original = None
        if self.static and inputs.ndim >= 5:
            B_original, T_original = inputs.shape[0], inputs.shape[1]
            inputs = inputs.reshape(-1, *inputs.shape[2:])
        for e in self.subs:
            e.features_hook_output = []
        if isinstance(inputs, torch.Tensor):
            inputs = inputs.to(dev)
        with torch.inference_mode(), torch.amp.autocast('cuda', enabled=True):
            self.model(inputs)  # every hook fires
        outs = []
        for ie, e in enumerate(self.subs):
            if ie not in which:
                e.features_hook_output = []
                continue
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
    return x if isinstance(x, dict) else x.to(dev)  # dicts go to the wrapper as they are (old code)


def batch_len(x):
    return len(next(iter(x.values()))) if isinstance(x, dict) else x.shape[0]


def take(x, i, j):
    return {k: v[i:j] for k, v in x.items()} if isinstance(x, dict) else x[i:j]


def norm(f):
    f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e6, neginf=-1e6)  # v4: fp32 first (1e6 is inf in fp16)
    return F.layer_norm(f, (f.shape[-1],), eps=1e-8).half()


def count_nonfinite(o):
    return torch.stack([torch.isnan(o).sum(), torch.isposinf(o).sum(), torch.isneginf(o).sum()])


def nonfinite_dict(c):
    return dict(zip(('nan', 'posinf', 'neginf'), (int(v) for v in c.cpu())))


class Videos(Dataset):
    """One item per distinct video of a family, loaded and preprocessed by a family dataset."""

    def __init__(self, ds, paths):
        self.ds, self.paths = ds, paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        ds = self.ds
        frames = ds._load_data(os.path.join(ds.video_path, self.paths[i]))
        return ds.preprocess(frames), i


# ---- disk I/O ---------------------------------------------------------------------------------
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


# ---- scoring (old metric classes, as phys_pilot.py) --------------------------------------------
HUMAN = {}


def human(kind, fam):
    base = kind.replace('Intra', '')
    fname = f'PhysionHuman{base}{fam}2024.nc'
    if fname not in HUMAN:
        HUMAN[fname] = xr.load_dataset(ensure_physion_file(fname), engine='h5netcdf')
    return HUMAN[fname]


def score(kind, fam, stim, gt, pred, beh):
    s = {}
    if 'Contact' in kind:
        yt = (np.asarray(gt) > 0.5).astype(int)
        s['gt_accuracy'] = accuracy_score(yt, pred)
        s['gt_f1_score'] = f1_score(yt, pred, average='binary', zero_division=0)
        yh = (np.asarray(beh) > 0.5).astype(int)
        s['human_accuracy'] = accuracy_score(yh, pred)
        s['human_f1_score'] = f1_score(yh, pred, average='binary', zero_division=0)
        md = pd.DataFrame({'stimulus_id': stim, 'choice': pred.astype(np.float32), 'label': np.asarray(gt, np.float32)})
        sc = ModelHumanCohenK()(md, human(kind, fam))
        s['cohen_kappa'] = float(sc['center'])
        s['error'] = float(sc.get('error', np.nan))
        s['model_accuracy'] = float(sc.get('accuracy', np.nan))
        for scen, kap in zip(sc.get('scenario', []), sc.get('raw_values', [])):
            s[f'{scen}_consistency'] = float(kap)
    else:
        yt = np.asarray(gt).astype(np.int64)
        s['gt_accuracy'] = accuracy_score(yt, pred)
        s['gt_f1_score'] = f1_score(yt, pred, average='macro', zero_division=0)
        md = pd.DataFrame({'stimulus_id': stim, 'choice': pred.astype(np.int64), 'contacts': yt})
        sc = ModelHumanAccuracyChebyshev()(md, human(kind, fam))
        for k, v in sc.items():
            if k != 'center' and np.isscalar(v):
                s[k] = float(v)
        s['score'] = float(sc['center'])
    return s


# ---- ridge (phys_pilot.py ridge(), split so two target sets share one eigendecomposition) -------
# phys_pilot.py's grid, 10.0 ** np.arange(-6, 4.0001, 0.5), written out: numpy's power gives values one
# bit apart on AVX-512 and AVX2 CPUs (node11: 9.999999999999999e-06, ..., 0.09999999999999999; node3/5:
# 1e-05, ..., 0.1), so the computed grid depended on the host. These are the AVX2 values (2026-11-07).
LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21


def target_table(sigma, grid=16):
    # row c = the training target for true cell c (label = row * 16 + col, as in the old metric)
    if sigma <= 0:
        return np.eye(grid * grid)
    r, c = np.divmod(np.arange(grid * grid), grid)
    d2 = (r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2
    w = np.exp(-d2 / (2.0 * sigma ** 2))
    return w / w.sum(1, keepdims=True)


TGT_SOFT = target_table(args.soft_sigma)
TGT_PLAIN = target_table(0.0)


def ridge_fit(G, tr, va, te):
    Ktr = G[np.ix_(tr, tr)]
    mtr = Ktr.mean(1)
    mu = Ktr.mean()
    Kc = Ktr - mtr[:, None] - mtr[None, :] + mu

    def cross(S):
        KS = G[np.ix_(S, tr)]
        return KS - KS.mean(1)[:, None] - mtr[None, :] + mu

    try:
        lam, U = torch.linalg.eigh(torch.from_numpy(Kc).to(dev))  # float64 on the GPU
        lam, U = lam.clamp_min(0).cpu().numpy(), U.cpu().numpy()
    except torch.linalg.LinAlgError as e:  # v3: the GPU solver did not converge -> LAPACK on the CPU
        log(f'eigh on the GPU failed ({str(e)[:70]}); kernel n {len(tr)}, finite {bool(np.isfinite(Kc).all())}, '
            f'trace {np.trace(Kc):.6g}, max |K| {np.abs(Kc).max():.6g} -> float64 eigh on the CPU')
        lam, U = np.linalg.eigh(Kc)
        lam = np.clip(lam, 0, None)
        log(f'CPU eigh done: eig min {lam.min():.4g}, max {lam.max():.4g}, > 1e-9 x max: {int((lam > 1e-9 * lam.max()).sum())}')
    if not (np.isfinite(lam).all() and np.isfinite(U).all()):  # v4: never score a broken solve
        raise RuntimeError(f'eigendecomposition not finite (kernel n {len(tr)}); no results written')
    scale = float(np.mean(np.diag(Kc)))
    return dict(lam=lam, U=U, scale=scale, KvU=cross(va) @ U, KtU=cross(te) @ U)


def ridge_pick(E, Y, y_va, k):
    lam, U, scale = E['lam'], E['U'], E['scale']
    ybar = Y.mean(0)
    UtY = U.T @ (Y - ybar)

    def predict(KU, a):
        out = KU @ (UtY / (lam + a)[:, None]) + ybar
        return (out[:, 0] > 0.5).astype(int) if k == 1 else out.argmax(1), out

    curve = []
    best = (-1.0, None)
    for lm in LAMS:
        pv, _ = predict(E['KvU'], lm * scale)
        acc = float(np.mean(pv == y_va))
        curve.append(dict(lam=float(lm), val_acc=acc))
        if acc >= best[0]:  # ties go to the larger alpha
            best = (acc, lm)
    pt, raw = predict(E['KtU'], best[1] * scale)
    return pt, raw, dict(lam=float(best[1]), alpha=float(best[1] * scale), val_acc=best[0], curve=curve,
                         diag_mean=scale, eig_min=float(lam.min()), eig_max=float(lam.max()))


def atomic(path, write, mode='w'):
    tmp = path + '.tmp'
    with open(tmp, mode) as fh:
        write(fh)
    os.replace(tmp, path)


def ridge_layer(l, fam, G, finfo):
    """All kinds of one family for one layer; results_<fam>.csv is written last."""
    if not np.isfinite(G).all():  # v4: stop before anything of this layer x family is written
        raise RuntimeError(f'{l} {fam}: the Gram has {int((~np.isfinite(G)).sum())} non-finite entries '
                           f'(raw output non-finite: {finfo.get("nonfinite")}); no results written')
    os.makedirs(LDIR[l], exist_ok=True)
    rows, curves, preds = [], {}, {}
    Fm = FAM[fam]
    for kind in KINDS:
        bn = bench_name(kind, fam)
        trs, tes = SETS[fam][kind]['train'], SETS[fam][kind]['test']
        tri, vai = robust_train_val_split(trs, test_size=0.1, random_state=args.seed, verbose=False)
        tri, vai = np.asarray(tri), np.asarray(vai)
        labels = np.asarray(trs.labels)
        is_c = 'Contact' in kind
        k = 1 if is_c else 256
        y_all = (labels > 0.5).astype(np.int64) if is_c else labels.astype(np.int64)
        y_tr, y_va = y_all[tri], y_all[vai]
        u_tr = np.array([Fm['index'][trs.stimulus_data[i]] for i in tri])
        u_va = np.array([Fm['index'][trs.stimulus_data[i]] for i in vai])
        u_te = np.array([Fm['index'][p] for p in tes.stimulus_data])
        stim = [os.path.basename(p) for p in tes.stimulus_data]
        gt = np.asarray(tes.labels)
        beh = np.asarray(tes.behavioral_targets, dtype=np.float64)
        base = dict(model=args.model, layer=l, family=fam, benchmark=bn, n_train=len(tri),
                    n_val=len(vai), n_test=len(u_te), P=finfo['P'])
        t = time.time()
        E = ridge_fit(G, u_tr, u_va, u_te)
        t_fit = time.time() - t
        if is_c:
            arms = [('ridge', 0.0, y_tr[:, None].astype(np.float64))]
        else:
            arms = [('ridge', args.soft_sigma, TGT_SOFT[y_tr])]
            if not args.no_plain:
                arms.append(('ridge_plain', 0.0, TGT_PLAIN[y_tr]))
        curves[bn] = {}
        for name, sg, Y in arms:
            t = time.time()
            pt, raw, info = ridge_pick(E, Y, y_va, k)
            s = score(kind, fam, stim, gt, pt, beh)
            rows.append(dict(base, soft_sigma=sg, method=name, **s, val_acc=info['val_acc'], pick=info['lam'],
                             train_s=t_fit + time.time() - t))
            curves[bn][name] = info
            preds[f'{bn}__{name}'] = pt
            preds[f'{bn}__{name}__raw'] = raw.astype(np.float32)
            log(f'{l} {bn} {name}: lam {info["lam"]:g} val {info["val_acc"]:.3f} test gt_acc {s["gt_accuracy"]:.3f}')
        preds[f'{bn}__stimulus'] = np.array(stim)
        preds[f'{bn}__gt'] = gt
    D = LDIR[l]
    atomic(os.path.join(D, f'preds_{fam}.npz'), lambda fh: np.savez_compressed(fh, **preds), 'wb')
    atomic(os.path.join(D, f'curves_{fam}.json'), lambda fh: json.dump(curves, fh))
    atomic(os.path.join(D, f'feat_info_{fam}.json'), lambda fh: json.dump(finfo, fh, indent=1))
    atomic(os.path.join(D, f'config_{fam}.json'), lambda fh: json.dump(cfg, fh, indent=1))
    atomic(os.path.join(D, f'results_{fam}.csv'), lambda fh: pd.DataFrame(rows).to_csv(fh, index=False))
    finish_layer(l)


# ---- model, then data (the pilot's order) -------------------------------------------------------
def gram_file(l, fam):
    return os.path.join(args.gram_dir, safe(f'{args.model}__{l}') + f'__{fam}')


def has_gram(l, fam):
    return bool(args.gram_dir) and os.path.exists(gram_file(l, fam) + '.json')


t = time.time()
cls, mid = get_model_class_and_id(args.model)
inst = cls()
EXT_L = [l for l in LAYERS if args.profile or any(l in TODO[fam] and not has_gram(l, fam) for fam in FAMILIES)]
MX = None
if EXT_L:
    model = inst.get_model(mid)
    compiled = hasattr(model, '_orig_mod')
    if compiled:
        model = model._orig_mod
    MX = MultiExtractor(model, [l.replace('_orig_mod.', '') for l in EXT_L], inst)
    log(f'model {args.model} compiled={compiled} static={inst.static} load {time.time() - t:.1f}s; '
        f'hooked {[e.layer_name for e in MX.subs]}')
SETS, FAM = {}, {}
for fam in FAMILIES:
    m = MOD[fam]
    SETS[fam] = {}
    for kind in KINDS:
        SETS[fam][kind] = dict(train=getattr(m, f'Physion{kind}{fam}Train')(preprocess=inst.preprocess_fn),
                               test=getattr(m, f'Physion{kind}{fam}Test')(preprocess=inst.preprocess_fn))
    paths, seen = [], set()
    for kind in KINDS:
        for part in ('train', 'test'):
            for p in SETS[fam][kind][part].stimulus_data:
                if p not in seen:
                    seen.add(p)
                    paths.append(p)
    FAM[fam] = dict(paths=paths, index={p: i for i, p in enumerate(paths)},
                    paths_md5=hashlib.md5('\n'.join(paths).encode()).hexdigest())
    log(f'{fam}: {len(paths)} distinct videos (md5 {FAM[fam]["paths_md5"][:8]}); ' + ', '.join(
        f'{k} train {len(SETS[fam][k]["train"])} test {len(SETS[fam][k]["test"])}' for k in KINDS))


def load_gram(l, fam):
    if not has_gram(l, fam):
        return None, None
    meta = json.load(open(gram_file(l, fam) + '.json'))
    if meta.get('paths_md5') != FAM[fam]['paths_md5'] or meta.get('gram_cols') != args.gram_cols:
        raise RuntimeError(f'{l} {fam}: the saved Gram in {args.gram_dir} does not match (paths or chunk)')
    return np.load(gram_file(l, fam) + '.npy'), meta['finfo']


def save_gram(l, fam, G, finfo):
    if args.gram_dir:
        os.makedirs(args.gram_dir, exist_ok=True)
        atomic(gram_file(l, fam) + '.npy', lambda fh: np.save(fh, G), 'wb')
        atomic(gram_file(l, fam) + '.json', lambda fh: json.dump(
            dict(paths_md5=FAM[fam]['paths_md5'], gram_cols=args.gram_cols, model=args.model, layer=l,
                 family=fam, finfo=finfo, script_md5=SCRIPT_MD5), fh, indent=1))



def extract_family(fam, layers):
    """Video passes over the family; calls ridge_layer(l, fam, G, finfo) as each layer's Gram completes."""
    Fm = FAM[fam]
    paths = Fm['paths']
    n = len(paths)
    which = [EXT_L.index(l) for l in layers]  # positions in MX.subs; extract() returns them in this order
    assert which == sorted(which)
    ds0 = SETS[fam][KINDS[0]]['train']
    plan = None
    shapes = [None] * len(layers)
    Gs = {}
    pool = ThreadPoolExecutor(args.io_threads)
    ip = 0
    while plan is None or ip < len(plan):
        loader = DataLoader(Videos(ds0, paths), batch_size=args.load_batch, shuffle=False,
                            num_workers=args.workers, pin_memory=not args.no_pin, collate_fn=custom_collate,
                            persistent_workers=False, prefetch_factor=2 if args.workers else None)
        files = {}  # li -> dict(fd, path, a, b, blocks=[(c0, c1, off)])
        pending = []
        torch.cuda.reset_peak_memory_stats()
        nonfin = [torch.zeros(3, dtype=torch.long, device=dev) for _ in layers]  # v4: NaN, +inf, -inf in the raw output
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
            B = batch_len(x)
            c = args.fwd_chunk or B
            for j0 in range(0, B, c):
                outs = MX.extract(take(x, j0, min(j0 + c, B)), which)
                fl = []
                for li, o in enumerate(outs):
                    nonfin[li] += count_nonfinite(o)
                    f = norm(o)
                    if f.ndim > 3:
                        raise RuntimeError(f'{layers[li]}: feature shape {tuple(f.shape)}: the old head took (B, D) or (B, T, D)')
                    if shapes[li] is None:
                        shapes[li] = tuple(f.shape[1:])
                    fl.append(f.reshape(f.shape[0], -1))
                del outs
                if args.profile:
                    continue
                if plan is None:
                    P = [int(np.prod(s)) for s in shapes]
                    plan = make_plan(P, n, BUDGET)
                    tot = sum(P) * n * 2 / 2**30
                    log(f'{fam}: ' + '; '.join(f'{l} {s} P {p:,}' for l, s, p in zip(layers, shapes, P)))
                    log(f'{fam}: features {tot:.1f} GB in all, budget {BUDGET / 2**30:.1f} GB -> {len(plan)} video pass(es)')
                if not files:
                    for li in sorted({it[0] for it in plan[ip]}):
                        bl = [(c0, c1) for (lj, c0, c1) in plan[ip] if lj == li]
                        off, blocks = 0, []
                        for c0, c1 in bl:
                            blocks.append((c0, c1, off))
                            off += n * (c1 - c0) * 2
                        fp = os.path.join(FEAT_DIR, f'{fam}_l{li}_p{ip}.bin')
                        fd = os.open(fp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                        files[li] = dict(fd=fd, path=fp, a=bl[0][0], b=bl[-1][1], blocks=blocks)
                r0 = i0 + j0
                for li, fv in files.items():
                    seg = fl[li][:, fv['a']:fv['b']].cpu().numpy()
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
                log(f'{fam} pass {ip}: batch {bi} videos {n_done}/{n} {time.time() - tb:.2f}s elapsed {el:.0f}s '
                    f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
            if args.profile and bi + 1 >= args.profile:
                break
        for fu in pending:
            fu.result()
        if plan is None and not args.profile:
            raise RuntimeError(f'{fam}: no videos came out of the loader')
        el = time.time() - t_pass
        rate = (el - t_first) / (n_done - n_first) if n_done > n_first else el / n_done
        if args.profile:
            pool.shutdown()
            return dict(n_videos=n, shapes=shapes, P=[int(np.prod(s)) for s in shapes],
                        gb=[n * int(np.prod(s)) * 2 / 2**30 for s in shapes], s_per_video=rate,
                        peak_fwd_gb=torch.cuda.max_memory_allocated() / 2**30, batches=n_done,
                        nonfinite=[nonfinite_dict(c) for c in nonfin])
        log(f'{fam} pass {ip}: {n_done} videos in {el:.0f}s ({rate:.3f} s/video after the first batch)')
        log(f'{fam} pass {ip}: raw output non-finite (nan, +inf, -inf): ' + '; '.join(
            f'{layers[li]} {tuple(nonfinite_dict(c).values())}' for li, c in enumerate(nonfin)))
        # Gram: this pass's blocks of each layer, in column order, added to what earlier passes gave
        for li, fv in files.items():
            t = time.time()
            G = torch.from_numpy(Gs.pop(li)).to(dev) if li in Gs else torch.zeros((n, n), dtype=torch.float64, device=dev)
            with ThreadPoolExecutor(1) as rd:
                bl = fv['blocks']
                fut = rd.submit(pread_block, fv['fd'], bl[0][2], n, bl[0][1] - bl[0][0])
                for kb in range(len(bl)):
                    buf = fut.result()
                    if kb + 1 < len(bl):
                        fut = rd.submit(pread_block, fv['fd'], bl[kb + 1][2], n, bl[kb + 1][1] - bl[kb + 1][0])
                    xc = torch.from_numpy(buf).to(dev).float()
                    G += (xc @ xc.T).double()
                    del xc, buf
            os.close(fv['fd'])
            os.remove(fv['path'])
            P_li = int(np.prod(shapes[li]))
            log(f'{fam} pass {ip}: {layers[li]} columns {fv["a"]:,}-{fv["b"]:,} of {P_li:,} into the Gram in {time.time() - t:.0f}s')
            if fv['b'] < P_li:
                Gs[li] = G.cpu().numpy()
                continue
            G = G.cpu().numpy()
            finfo = dict(shape=list(shapes[li]), P=P_li, n_videos=n, passes=len(plan),
                         pass_s=el, s_per_video=rate, peak_fwd_gb=torch.cuda.max_memory_allocated() / 2**30,
                         nonfinite=nonfinite_dict(nonfin[li]))
            save_gram(layers[li], fam, G, finfo)
            ridge_layer(layers[li], fam, G, finfo)
            del G
        ip += 1
    pool.shutdown()


PROF = {}
for fam in FAMILIES:
    todo = LAYERS if args.profile else TODO[fam]
    if not todo:
        continue
    ext = []
    for l in todo:
        G, finfo = (None, None) if args.profile else load_gram(l, fam)
        if G is not None:
            log(f'{l} {fam}: Gram loaded from {args.gram_dir}')
            ridge_layer(l, fam, G, finfo)
        else:
            ext.append(l)
    if ext:
        r = extract_family(fam, ext)
        if args.profile:
            PROF[fam] = r
            log(f'{fam} profile: ' + json.dumps(r))

if args.profile:
    PROF['layers'] = LAYERS
    PROF['gpu'] = torch.cuda.get_device_name(0)
    PROF['gpu_total_gb'] = torch.cuda.get_device_properties(0).total_memory / 2**30
    json.dump(PROF, open(os.path.join(RUN_DIR, 'profile.json'), 'w'), indent=1)
shutil.rmtree(FEAT_DIR, ignore_errors=True)
log(f'done in {(time.time() - T0) / 60:.1f} min')
