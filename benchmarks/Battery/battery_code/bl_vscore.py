#!/usr/bin/env python3
"""Before-learning paper, stage 1 (2026-11-19): possible vs impossible readouts from one video Gram.

One Gram = one layer of one model on one video set: the raw N x N float64 Gram of bl_video_gram.py (not centred), over
the rows of <set>_rows.csv (columns row, scene, pair, possible, condition). No model is run here.

For each condition of the set, and for all conditions together ('all'):
  - outer cross-validation: the scenes are shuffled (seed 42) and dealt into 5 folds; every video of a scene is in the
    same fold, so a readout never sees any video of the scenes it is tested on;
  - inside each outer training part, lam is picked by a second, 4-fold split of the training scenes (the same
    dealing), by the pooled score below on the inner held-out videos; ties go to the larger lam;
  - readout: the dual-form ridge of the Physion runs. Kernel centred with the training rows' mean (exact, because the
    Gram is raw), float64 eigh, alpha = lam x mean diagonal of the centred training kernel, lam from the 21 values of
    phys_scale_v5.py; target 1 = impossible, 0 = possible, centred with the training mean;
  - the score that counts is the matched-pair accuracy: over held-out pairs (one possible + one impossible video of the
    same scene), the share where the impossible video gets the higher readout (a tie counts one half). Chance = 0.5
    whatever the readout's offset. When a set has no pairs, the score is the video AUC instead.
Also reported: video accuracy (readout > 0.5), video AUC, the lam picked in each outer fold, and every video's
held-out readout (npz) for later comparisons with people and between models.

v2 (2026-11-20): the same computation, bit for bit; the npz also keeps, per condition, each video's outer fold
(<cond>__fold) and the inner validation score of every lam in every outer fold (<cond>__val, folds x lams). With these,
the layer can be picked like lam, inside each outer training part (bl_vsummary.py), instead of on the held-out score.

Usage: bl_vscore.py --rows <set>_rows.csv --gram <name>.npy --out_dir <dir>
Writes <out_dir>/<name>.csv last (by rename), so a rerun skips what is done.
"""
VERSION = 'bl_vscore.py v2'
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
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--inner', type=int, default=4)
args = ap.parse_args()

LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21
SEED = 42
NAME = os.path.basename(args.gram)[:-4]
OUT = os.path.join(args.out_dir, NAME + '.csv')
if os.path.exists(OUT):
    print('done already:', OUT)
    sys.exit(0)
os.makedirs(args.out_dir, exist_ok=True)
T0 = time.time()

rows = pd.read_csv(args.rows, dtype={'scene': str, 'pair': str, 'condition': str}, keep_default_na=False)
assert (rows['row'].values == np.arange(len(rows))).all()
rows_md5 = hashlib.md5(open(args.rows, 'rb').read()).hexdigest()
side = json.load(open(args.gram[:-4] + '.json'))
assert int(side['n_rows']) == len(rows) and side['rows_md5'] == rows_md5, 'the Gram was made from another rows csv'
G = np.load(args.gram)
assert G.shape == (len(rows), len(rows)) and G.dtype == np.float64 and np.isfinite(G).all()
Y = 1.0 - rows['possible'].values.astype(float)  # 1 = impossible
HAS_PAIRS = bool((rows['pair'] != '').all())
CONDS = sorted(pd.unique(rows['condition'])) + ['all']
print(f'{NAME}: {len(rows)} videos, conditions {CONDS}, pairs {HAS_PAIRS}', flush=True)


def deal(scenes, k, seed):
    """Shuffle the distinct scenes with a fixed seed and deal them into k folds -> fold number per scene."""
    u = np.array(sorted(set(scenes)))
    p = np.random.RandomState(seed).permutation(len(u))
    return {s: i % k for i, s in enumerate(u[p])}


def centre(K, tr):
    m = K[tr].mean(axis=0)
    return K - m[None, :] - m[:, None] + m[tr].mean()


def fit_all(K, tr, te, y):
    """Held-out readouts of te for every lam, fit on tr."""
    Kc = centre(K, tr)
    Ktt = Kc[np.ix_(tr, tr)]
    S, U = np.linalg.eigh(Ktt)
    assert np.isfinite(S).all()
    S = np.clip(S, 0.0, None)
    ybar = y[tr].mean()
    Uty = U.T @ (y[tr] - ybar)
    md = np.trace(Ktt) / len(tr)
    Kte = Kc[np.ix_(te, tr)] @ U
    return np.stack([Kte @ (Uty / (S + lam * md)) + ybar for lam in LAMS])  # (n_lams, n_te)


def pair_acc(score, pairs, y):
    """Share of complete pairs where the impossible video scores higher (ties = 1/2); nan if no complete pair."""
    d = pd.DataFrame(dict(p=pairs, y=y, s=score))
    w = d.pivot_table(index='p', columns='y', values='s', aggfunc='first')
    if 0.0 not in w.columns or 1.0 not in w.columns:
        return np.nan, 0
    w = w.dropna()
    if not len(w):
        return np.nan, 0
    diff = w[1.0].values - w[0.0].values
    return float(((diff > 0) + 0.5 * (diff == 0)).mean()), len(w)


def auc(score, y):
    r = pd.Series(score).rank().values
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def crit(score, pairs, y):
    return pair_acc(score, pairs, y)[0] if HAS_PAIRS else auc(score, y)


res, keep = [], {}
for cond in CONDS:
    idx = np.arange(len(rows)) if cond == 'all' else np.flatnonzero(rows['condition'].values == cond)
    K = G[np.ix_(idx, idx)]
    y = Y[idx]
    sc = rows['scene'].values[idx]
    pr = rows['pair'].values[idx]
    fo = deal(sc, args.folds, SEED)
    fold = np.array([fo[s] for s in sc])
    oof = np.full(len(idx), np.nan)
    lams, vals = [], []
    for f in range(args.folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        # inner split of the training scenes, to pick lam
        fi = deal(sc[tr], args.inner, SEED + 1 + f)
        ifold = np.array([fi[s] for s in sc[tr]])
        inner = np.full((len(LAMS), len(tr)), np.nan)
        for g in range(args.inner):
            a, b = tr[ifold != g], tr[ifold == g]
            inner[:, ifold == g] = fit_all(K, a, b, y)
        val = [crit(inner[k], pr[tr], y[tr]) for k in range(len(LAMS))]
        best = max(range(len(LAMS)), key=lambda k: (val[k], k))
        lams.append(float(LAMS[best]))
        vals.append(val)
        oof[te] = fit_all(K, tr, te, y)[best]
    assert np.isfinite(oof).all()
    pa, npairs = pair_acc(oof, pr, y) if HAS_PAIRS else (np.nan, 0)
    res.append(dict(name=NAME, model=side['model_identifier'], layer=side['layer_name'], condition=cond,
                    n_videos=len(idx), n_scenes=len(set(sc)), n_pairs=npairs, pair_acc=pa,
                    video_acc=float(((oof > 0.5) == (y == 1)).mean()), video_auc=auc(oof, y),
                    lams=' '.join(f'{v:.1e}' for v in lams)))
    keep[f'{cond}__rows'] = idx.astype(np.int32)
    keep[f'{cond}__readout'] = oof.astype(np.float32)
    keep[f'{cond}__fold'] = fold.astype(np.int8)
    keep[f'{cond}__val'] = np.array(vals, dtype=np.float64)  # (folds, lams); nan where a criterion had no pair
    print(f'  {cond:14s} videos {len(idx):5d} scenes {len(set(sc)):4d} pairs {npairs:4d} pair acc {pa:.3f} '
          f'video acc {res[-1]["video_acc"]:.3f} auc {res[-1]["video_auc"]:.3f} lams {res[-1]["lams"]}', flush=True)

np.savez_compressed(os.path.join(args.out_dir, NAME + '.readout.tmp.npz'), **keep)
os.replace(os.path.join(args.out_dir, NAME + '.readout.tmp.npz'), os.path.join(args.out_dir, NAME + '.readout.npz'))
t = pd.DataFrame(res)
t['n_nonfinite'] = int(side.get('n_nonfinite', 0))
t['rows_md5'] = rows_md5
t['version'] = VERSION
t['script_md5'] = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
t['host'] = socket.gethostname()
t.to_csv(OUT + '.tmp', index=False)
os.replace(OUT + '.tmp', OUT)
print(f'wrote {OUT} ({len(t)} lines) in {time.time() - T0:.0f}s')
