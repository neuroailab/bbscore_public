#!/usr/bin/env python3
"""Before-learning paper, stage 1 (2026-11-19): ridge readouts of the new photo tasks from one gram.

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

Usage: bl_score.py --rows <group>_rows.csv --gram <name>.npy --out_dir <dir> [--tasks a,b]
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

ap = argparse.ArgumentParser()
ap.add_argument('--rows', required=True)
ap.add_argument('--gram', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--tasks', default='', help='comma-separated subset (default: every task of the rows csv)')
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
print(f'{NAME}: {len(rows)} rows, {len(TASKS)} tasks, protocols {PROTOS}', flush=True)


def block(idx):
    """The idx x idx sub-block in float64 (rows read in file order, then put back in idx order)."""
    order = np.argsort(idx)
    srt = idx[order]
    B = np.empty((len(idx), len(idx)), dtype=np.float64)
    for a in range(0, len(srt), 2048):
        B[a:a + 2048] = np.asarray(G[srt[a:a + 2048]])[:, srt]
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return B[np.ix_(inv, inv)]


def centre(K, tr):
    """Centre every row and column of K with the means over the training positions tr."""
    m = K[tr].mean(axis=0)  # mean over training rows, for every column
    mm = m[tr].mean()
    return K - m[None, :] - m[:, None] + mm


def onehot(lab, classes):
    pos = {c: k for k, c in enumerate(classes)}
    Y = np.zeros((len(lab), len(classes)))
    for i, c in enumerate(lab):
        if c in pos:
            Y[i, pos[c]] = 1.0
    return Y


def fit(Kc, tr, Y):
    """Eigendecomposition of the centred training kernel and the pieces every lam shares."""
    Ktt = Kc[np.ix_(tr, tr)]
    S, U = np.linalg.eigh(Ktt)
    assert np.isfinite(S).all()
    S = np.clip(S, 0.0, None)
    ybar = Y.mean(axis=0)
    return S, U, U.T @ (Y - ybar), ybar, np.trace(Ktt) / len(tr)


def scores(Kc, tr, to, S, U, UtY, ybar, alpha):
    coef = U @ (UtY / (S + alpha)[:, None])
    return Kc[np.ix_(to, tr)] @ coef + ybar


def acc(sc, lab, classes):
    pred = np.asarray(classes)[sc.argmax(axis=1)]
    return float((pred == lab).mean())


res, keep = [], {}
for task in TASKS:
    for proto in PROTOS:
        sp = rows['split_' + proto].values
        sel = (rows['task'].values == task) & np.isin(sp, ('train', 'val', 'test'))
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        s, lab = sp[idx], rows['label'].values[idx]
        tr, va, te = (np.flatnonzero(s == k) for k in ('train', 'val', 'test'))
        assert len(tr) and len(va) and len(te), (task, proto, len(tr), len(va), len(te))
        K = block(idx)
        assert np.isfinite(K).all()
        # 1. pick lam: fit on train, read val
        classes = sorted(set(lab[tr]))
        Kc = centre(K, tr)
        S, U, UtY, ybar, md = fit(Kc, tr, onehot(lab[tr], classes))
        val = [acc(scores(Kc, tr, va, S, U, UtY, ybar, lam * md), lab[va], classes) for lam in LAMS]
        best = max(range(len(LAMS)), key=lambda k: (val[k], k))  # ties -> larger lam
        lam = float(LAMS[best])
        a_fit = acc(scores(Kc, tr, te, S, U, UtY, ybar, lam * md), lab[te], classes)
        # 2. refit on train + val at that lam
        tv = np.concatenate([tr, va])
        classes2 = sorted(set(lab[tv]))
        Kc2 = centre(K, tv)
        S2, U2, UtY2, ybar2, md2 = fit(Kc2, tv, onehot(lab[tv], classes2))
        sc = scores(Kc2, tv, te, S2, U2, UtY2, ybar2, lam * md2)
        a_refit = acc(sc, lab[te], classes2)
        vc = pd.Series(lab[te]).value_counts()
        res.append(dict(name=NAME, model=side['model_identifier'], layer=side['layer_name'], task=task, proto=proto,
                        n_train=len(tr), n_val=len(va), n_test=len(te), n_classes_train=len(classes),
                        n_classes_test=int(vc.size), majority_test=float(vc.iloc[0] / len(te)),
                        lam=lam, acc_val=val[best], acc_test_fit=a_fit, acc_test_refit=a_refit,
                        val_path=' '.join(f'{v:.4f}' for v in val)))
        keep[f'{task}__{proto}__scores'] = sc.astype(np.float32)
        keep[f'{task}__{proto}__rows'] = idx[te].astype(np.int32)
        keep[f'{task}__{proto}__classes'] = np.asarray(classes2)
        print(f'  {task:34s} {proto:6s} n {len(tr)}/{len(va)}/{len(te)} classes {len(classes):4d} lam {lam:8.1e} '
              f'val {val[best]:.3f} test {a_fit:.3f} refit {a_refit:.3f} (majority {vc.iloc[0] / len(te):.3f})',
              flush=True)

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
