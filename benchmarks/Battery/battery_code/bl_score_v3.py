#!/usr/bin/env python3
"""bl_score_v3.py (2026-12-14 17:20) = bl_score_v2.py (70c8a593, header below) with two guards on the card lam search; every
number is computed as in v2.
Why: on the lab A40s (torch 2.9.1+cu126) the card float32 eigh refuses n > 26,733 rows (cusolver INVALID_VALUE at the
workspace query; bisection on node9 card 4, identity input, 2026-12-14 16:40-17:00), and v2 only caught card
out-of-memory, so a refused eigh would end the scorer. SSv2 (33,689 training rows) is the only action set above the
limit (HMDB51 ~3,200, UCF101 ~8,600, Diving48 13,094).
What v3 changes:
  - --lam_dev auto sends n > EIGH_CUDA_MAX (26,733) straight to v2's CPU path (numpy float32 eigh);
  - any other card error in the lam search (not out-of-memory) falls back to the same CPU path at once.
The CPU path, the fits, the tie rule, the lam grid and the csv columns are v2's.

v2 header:
Before-learning paper (2026-12-14): bl_score.py v2 = v1 (da0d6bdd, header below) with the cz battery's "f32h" readout.

Why: v1 does two float64 CPU eighs per task and protocol (train rows; train + val rows) and holds ~5 float64 copies
of the task block. For SSv2 (33,689 train / 37,433 train + val rows) that is hours and ~70 GB of RAM per layer; the
action-set step has 758 layers.
What v2 changes (the readout definition, the lam grid, the tie rule and the csv columns of v1 are kept):
  - lam search (val accuracy for each of the 21 lams, fit on the train rows): float32 eigh of the centred training
    kernel on the card (--lam_dev auto|cuda|cpu; auto = cuda when the card has room, else numpy float32 on the CPU).
    This is the f32h readout of the cz battery (REGISTRY §187 add 19:00-20:48, 2026-12-11; adopted there after a
    one-model test, 6/7 readouts within 0.003). cuSOLVER float32 eigh fails above 46,340 rows; SSv2 has 33,689.
  - the two fits that give the reported numbers are float64 on the CPU at the picked lam, by Cholesky of K + alpha I:
    acc_test_fit (fit on train) and acc_test_refit (refit on train + val). v1 gets these from its float64 eigh with
    eigenvalues below 0 set to 0; with alpha > 0 the two are the same solve up to rounding. If the Cholesky fails,
    that fit falls back to v1's clipped float64 eigh (column readout says which).
  - acc_val = float64 val accuracy at the picked lam (as v1); acc_val_f32 and val_path = the float32 search.
  - memory: the task block is read once in train | val | test order and centred in place (one float64 copy plus the
    Cholesky matrix), so the sub-blocks are slices. Values are v1's up to summation order.
New columns: acc_val_f32, readout, lam_dev, t_search_s, t_fits_s.

v1 header:
One gram = one layer of one model (or the raw-pixel arm) on one photo group: an N x N centred, trace-normalised
linear gram over the rows of <group>_rows.csv (vg_gram_extract_v6.py; pixels = the BBScore model pixel). Every task of
the group is scored from its own sub-block of that gram, so no model is run here.

Rows csv columns used: row, task, label, and one column per protocol named split_<protocol> with the values
train / val / test (anything else = the row is not part of that protocol). A task can have several protocols (for
example 1,000 and 10,000 training photos); each is scored on its own.

The readout is the dual-form ridge of the Physion runs (phys_scale_v5.py), on class one-hot targets:
  - kernel = the sub-block of the gram in float64, centred with the mean over the training rows (the global centring
    and the trace scale of the stored gram drop out: re-centring a sub-block is exact, and alpha is relative);
  - float64 eigh of the centred training kernel (eigenvalues below 0 set to 0: the stored gram is float32);
  - alpha = lam x mean diagonal of the centred training kernel, lam = 10^(-6..4) in steps of 0.5;
  - lam picked by accuracy on the val rows (ties go to the larger lam);
  - targets: one-hot over the classes present in the training rows, centred with the training mean; a test photo
    whose class has no training photo counts as an error.
Two test numbers per task and protocol:
  acc_test_fit    the fit on the train rows at the picked lam (how the Physion runs are scored);
  acc_test_refit  the same lam refit on train + val (the VTAB-1k way: 800 + 200 -> 1,000).
Also kept: every lam's val accuracy, the majority-class rate of the test rows, and the test photos' class scores
under the refit (npz), for comparisons with people's answers.

Usage: bl_score_v2.py --rows <group>_rows.csv --gram <name>.npy --out_dir <dir> [--tasks a,b] [--lam_dev auto]
Writes <out_dir>/<name>.csv last (by rename), so a rerun skips what is done.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
import scipy.linalg

ap = argparse.ArgumentParser()
ap.add_argument('--rows', required=True)
ap.add_argument('--gram', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--tasks', default='', help='comma-separated subset (default: every task of the rows csv)')
ap.add_argument('--lam_dev', default='auto', choices=['auto', 'cuda', 'cpu'])
args = ap.parse_args()

# the 21 values of phys_scale_v5.py, written out (numpy's power differs in the last bit across CPUs)
LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21
NAME = os.path.basename(args.gram)[:-4]
OUT = os.path.join(args.out_dir, NAME + '.csv')
if os.path.exists(OUT):
    print('done already:', OUT)
    sys.exit(0)
os.makedirs(args.out_dir, exist_ok=True)
T0 = time.time()

rows = pd.read_csv(args.rows, dtype={'task': str}, keep_default_na=False)
assert (rows['row'].values == np.arange(len(rows))).all()
rows_md5 = hashlib.md5(open(args.rows, 'rb').read()).hexdigest()
side = json.load(open(args.gram[:-4] + '.json'))
assert int(side['n_rows']) == len(rows), (side['n_rows'], len(rows))
assert side['rows_md5'] == rows_md5, 'the gram was made from another rows csv'
NONFIN = int(side.get('n_nonfinite', 0))  # recorded, as in the VG and Physion runs (the extractor already handled them)
G = np.load(args.gram, mmap_mode='r')
assert G.shape == (len(rows), len(rows)), G.shape
PROTOS = [c[len('split_'):] for c in rows.columns if c.startswith('split_')]
assert PROTOS, 'no split_<protocol> column'
TASKS = [t for t in pd.unique(rows['task']) if t]
if args.tasks:
    TASKS = [t for t in TASKS if t in set(args.tasks.split(','))]
print(f'{NAME}: {len(rows)} rows, {len(TASKS)} tasks, protocols {PROTOS}, lam_dev {args.lam_dev}', flush=True)


def block(idx):
    """The idx x idx sub-block in float64, rows and columns in idx order (each chunk read in file order)."""
    B = np.empty((len(idx), len(idx)), dtype=np.float64)
    for a in range(0, len(idx), 2048):
        r = idx[a:a + 2048]
        o = np.argsort(r)
        B[a + o] = np.asarray(G[r[o]])[:, idx]
    return B


def centre_(K, m, mm, sign=1.0):
    """In place: K <- K - sign (m[None, :] + m[:, None]) + sign mm."""
    K -= sign * m[None, :]
    K -= sign * m[:, None]
    K += sign * mm


def onehot(lab, classes):
    pos = {c: k for k, c in enumerate(classes)}
    Y = np.zeros((len(lab), len(classes)))
    for i, c in enumerate(lab):
        if c in pos:
            Y[i, pos[c]] = 1.0
    return Y


def acc(sc, lab, classes):
    pred = np.asarray(classes)[np.asarray(sc).argmax(axis=1)]
    return float((pred == lab).mean())


EIGH_CUDA_MAX = 26733  # v3: largest n the card float32 eigh accepts on the lab A40s (torch 2.9.1+cu126), measured


def pick_dev(n):
    """cuda when the card has room for a float32 eigh of n rows (~5 n^2 x 4 bytes + 2 GB, a guess with margin)."""
    if args.lam_dev == 'cpu':
        return 'cpu'
    if args.lam_dev == 'auto' and n > EIGH_CUDA_MAX:
        print(f'  lam search on cpu: {n} training rows > {EIGH_CUDA_MAX}, the card eigh limit', flush=True)
        return 'cpu'
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('no cuda')
        free, _ = torch.cuda.mem_get_info()
        if args.lam_dev == 'cuda' or free > 5 * n * n * 4 + (2 << 30):
            return 'cuda'
        print(f'  lam search on cpu: card has {free / 2**30:.1f} GB free', flush=True)
    except Exception as e:  # noqa: BLE001
        if args.lam_dev == 'cuda':
            raise
        print('  lam search on cpu:', str(e)[:120], flush=True)
    return 'cpu'


def val_path_f32(Ktt, Kvt, Y, classes, lab_va, md):
    """Float32 eigh of the centred training kernel (eigenvalues below 0 set to 0); val accuracy for every lam."""
    n = Ktt.shape[0]
    dev = pick_dev(n)
    Yc = (Y - Y.mean(axis=0)).astype(np.float32)
    ybar = Y.mean(axis=0).astype(np.float32)
    cls = np.asarray(classes)
    if dev == 'cuda':
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        for attempt in range(2):
            try:
                S, U = torch.linalg.eigh(torch.from_numpy(np.ascontiguousarray(Ktt, dtype=np.float32)).cuda())
                S = torch.clamp(S, min=0.0)
                UtY = U.T @ torch.from_numpy(Yc).cuda()
                KvU = torch.from_numpy(np.ascontiguousarray(Kvt, dtype=np.float32)).cuda() @ U
                del U
                yb = torch.from_numpy(ybar).cuda()
                val = []
                for lam in LAMS:
                    p = (KvU @ (UtY / (S + float(lam * md))[:, None]) + yb).argmax(dim=1).cpu().numpy()
                    val.append(float((cls[p] == lab_va).mean()))
                del S, UtY, KvU, yb
                torch.cuda.empty_cache()
                return val, 'cuda'
            except torch.cuda.OutOfMemoryError:
                S = U = UtY = KvU = yb = None
                torch.cuda.empty_cache()
                print(f'  cuda out of memory in the lam search (try {attempt + 1}); waiting 60 s', flush=True)
                time.sleep(60)
            except Exception as e:  # noqa: BLE001  (v3: e.g. cusolver refusing the size; not retried)
                S = U = UtY = KvU = yb = None
                print(f'  card error in the lam search: {type(e).__name__}: {str(e)[:160]}', flush=True)
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                break
        print('  lam search falls back to cpu', flush=True)
    S, U = np.linalg.eigh(np.asarray(Ktt, dtype=np.float32))
    S = np.clip(S, 0.0, None)
    UtY = U.T @ Yc
    KvU = np.asarray(Kvt, dtype=np.float32) @ U
    del U
    val = [acc(KvU @ (UtY / (S + np.float32(lam * md))[:, None]) + ybar, lab_va, classes) for lam in LAMS]
    return val, 'cpu'


def fit64(Ktt, Y, alpha):
    """Float64 dual coefficients at one alpha: Cholesky of K + alpha I; v1's clipped eigh if that fails."""
    ybar = Y.mean(axis=0)
    A = np.array(Ktt, dtype=np.float64, order='F')
    A[np.diag_indices_from(A)] += alpha
    try:
        cf = scipy.linalg.cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
        return scipy.linalg.cho_solve(cf, Y - ybar, check_finite=False), ybar, 'f64chol'
    except np.linalg.LinAlgError:
        del A
        S, U = np.linalg.eigh(np.asarray(Ktt))
        S = np.clip(S, 0.0, None)
        return U @ ((U.T @ (Y - ybar)) / (S + alpha)[:, None]), ybar, 'f64eigh'


res, keep = [], {}
for task in TASKS:
    for proto in PROTOS:
        sp = rows['split_' + proto].values
        sel = (rows['task'].values == task) & np.isin(sp, ('train', 'val', 'test'))
        idx0 = np.flatnonzero(sel)
        if not len(idx0):
            continue
        s0 = sp[idx0]
        tr0, va0, te0 = (np.flatnonzero(s0 == k) for k in ('train', 'val', 'test'))
        assert len(tr0) and len(va0) and len(te0), (task, proto, len(tr0), len(va0), len(te0))
        idx = idx0[np.concatenate([tr0, va0, te0])]  # train | val | test, each in file order (as v1's tr, va, te)
        ntr, nva = len(tr0), len(va0)
        ntv = ntr + nva
        lab = rows['label'].values[idx]
        TR, VA, TE, TV = slice(0, ntr), slice(ntr, ntv), slice(ntv, None), slice(0, ntv)
        K = block(idx)
        assert np.isfinite(K).all()
        m1 = K[TR].mean(axis=0)
        mm1 = m1[TR].mean()
        m2 = K[TV].mean(axis=0)
        mm2 = m2[TV].mean()
        t1 = time.time()
        # 1. pick lam: fit on train, read val (float32 search), then the float64 fit at that lam
        centre_(K, m1, mm1)
        classes = sorted(set(lab[TR]))
        Y = onehot(lab[TR], classes)
        md = np.trace(K[TR, TR]) / ntr
        val32, ldev = val_path_f32(K[TR, TR], K[VA, TR], Y, classes, lab[VA], md)
        best = max(range(len(LAMS)), key=lambda k: (val32[k], k))  # ties -> larger lam
        lam = float(LAMS[best])
        t2 = time.time()
        coef, ybar, ro1 = fit64(K[TR, TR], Y, lam * md)
        a_val = acc(K[VA, TR] @ coef + ybar, lab[VA], classes)
        a_fit = acc(K[TE, TR] @ coef + ybar, lab[TE], classes)
        del coef
        # 2. refit on train + val at that lam, float64 (re-centre in place with the train + val means)
        centre_(K, m1, mm1, sign=-1.0)
        centre_(K, m2, mm2)
        classes2 = sorted(set(lab[TV]))
        md2 = np.trace(K[TV, TV]) / ntv
        coef2, ybar2, ro2 = fit64(K[TV, TV], onehot(lab[TV], classes2), lam * md2)
        sc = K[TE, TV] @ coef2 + ybar2
        a_refit = acc(sc, lab[TE], classes2)
        del coef2, K
        t3 = time.time()
        vc = pd.Series(lab[TE]).value_counts()
        res.append(dict(name=NAME, model=side['model_identifier'], layer=side['layer_name'], task=task, proto=proto,
                        n_train=ntr, n_val=nva, n_test=len(te0), n_classes_train=len(classes),
                        n_classes_test=int(vc.size), majority_test=float(vc.iloc[0] / len(te0)),
                        lam=lam, acc_val=a_val, acc_test_fit=a_fit, acc_test_refit=a_refit,
                        val_path=' '.join(f'{v:.4f}' for v in val32), acc_val_f32=val32[best],
                        readout=ro1 if ro1 == ro2 else f'{ro1}/{ro2}', lam_dev=ldev,
                        t_search_s=round(t2 - t1, 1), t_fits_s=round(t3 - t2, 1)))
        keep[f'{task}__{proto}__scores'] = sc.astype(np.float32)
        keep[f'{task}__{proto}__rows'] = idx[TE].astype(np.int32)
        keep[f'{task}__{proto}__classes'] = np.asarray(classes2)
        print(f'  {task:34s} {proto:6s} n {ntr}/{nva}/{len(te0)} classes {len(classes):4d} lam {lam:8.1e} '
              f'val {a_val:.3f} (f32 {val32[best]:.3f}) test {a_fit:.3f} refit {a_refit:.3f} '
              f'(majority {vc.iloc[0] / len(te0):.3f}) search {ldev} {t2 - t1:.0f}s fits {t3 - t2:.0f}s', flush=True)

np.savez_compressed(os.path.join(args.out_dir, NAME + '.scores.tmp.npz'), **keep)
os.replace(os.path.join(args.out_dir, NAME + '.scores.tmp.npz'), os.path.join(args.out_dir, NAME + '.scores.npz'))
t = pd.DataFrame(res)
t['rows_md5'] = rows_md5
t['n_nonfinite'] = NONFIN
t['script_md5'] = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
t['host'] = socket.gethostname()
t.to_csv(OUT + '.tmp', index=False)
os.replace(OUT + '.tmp', OUT)
print(f'wrote {OUT} ({len(t)} lines) in {time.time() - T0:.0f}s')
