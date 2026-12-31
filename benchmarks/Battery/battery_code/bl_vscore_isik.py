#!/usr/bin/env python3
"""Before-learning paper, Stage 2 video run (2026-12-01): Isik social ratings from one video Gram.

Rules: bl_vscore_isik_rules.json (written first). One Gram = one layer of one model on the 250 Isik clips (raw N x N
float64 Gram of bl_video_gram.py v2). For each of the 12 ratings separately: lam by 5-fold CV inside the 200 train
clips (minus summed squared error, ties to the larger lam), one fit on the 200 at that lam, Pearson r (and Spearman
rho) on the 50 test clips. The ridge is bl_score.py's (functions copied, as in bl_score2.py). No model is run here.

Usage: bl_vscore_isik.py --rows isik_rows.csv --out_dir <dir> --grams a.npy [b.npy ...]
Writes <out_dir>/<name>.csv last (by rename) and <out_dir>/<name>.test.npz (test predictions); a gram whose csv
exists is skipped, so a rerun does only what is missing.
"""
VERSION = 'bl_vscore_isik.py v1'
import argparse
import hashlib
import json
import os
import socket
import time

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--rows', required=True)
ap.add_argument('--grams', nargs='+', required=True)
ap.add_argument('--out_dir', required=True)
args = ap.parse_args()

LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21
RATINGS = ['indoor', 'expanse', 'transitivity', 'agent_distance', 'facingness', 'joint_action', 'communication',
           'cooperation', 'dominance', 'intimacy', 'valence', 'arousal']
SCRIPT_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
rows = pd.read_csv(args.rows, keep_default_na=False)
assert (rows['row'].values == np.arange(len(rows))).all()
ROWS_MD5 = hashlib.md5(open(args.rows, 'rb').read()).hexdigest()
TR = np.flatnonzero(rows['split'].values == 'train')
TE = np.flatnonzero(rows['split'].values == 'test')
assert len(rows) == 250 and len(TR) == 200 and len(TE) == 50, (len(rows), len(TR), len(TE))
Y = rows[RATINGS].astype(np.float64).values
assert np.isfinite(Y).all()
FOLDS = np.array_split(np.random.RandomState(42).permutation(len(TR)), 5)  # positions within TR
os.makedirs(args.out_dir, exist_ok=True)


# ---------------- ridge (bl_score.py, copied) ----------------
def centre(K, tr):
    m = K[tr].mean(axis=0)
    mm = m[tr].mean()
    return K - m[None, :] - m[:, None] + mm


def fit(Kc, tr, Y):
    Ktt = Kc[np.ix_(tr, tr)]
    S, U = np.linalg.eigh(Ktt)
    assert np.isfinite(S).all()
    S = np.clip(S, 0.0, None)
    ybar = Y.mean(axis=0)
    return S, U, U.T @ (Y - ybar), ybar, np.trace(Ktt) / len(tr)


def scores(Kc, tr, to, S, U, UtY, ybar, alpha):
    coef = U @ (UtY / (S + alpha)[:, None])
    return Kc[np.ix_(to, tr)] @ coef + ybar


def score_gram(gram):
    name = os.path.basename(gram)[:-4]
    out = os.path.join(args.out_dir, name + '.csv')
    if os.path.exists(out):
        print('done already:', out)
        return
    t0 = time.time()
    side = json.load(open(gram[:-4] + '.json'))
    assert int(side['n_rows']) == len(rows) and side['rows_md5'] == ROWS_MD5, 'the Gram was made from another rows csv'
    G = np.load(gram, allow_pickle=False)
    assert G.shape == (len(rows), len(rows)) and G.dtype == np.float64 and np.isfinite(G).all()
    K = G[np.ix_(TR, TR)]  # train clips only for the lam choice
    ytr = Y[TR]
    sse = np.zeros((len(LAMS), len(RATINGS)))
    for f in FOLDS:
        a = np.setdiff1d(np.arange(len(TR)), f)
        Kc = centre(K, a)
        S, U, UtY, ybar, md = fit(Kc, a, ytr[a])
        for k, lam in enumerate(LAMS):
            sse[k] += ((scores(Kc, a, f, S, U, UtY, ybar, lam * md) - ytr[f]) ** 2).sum(axis=0)
    Kc = centre(G, TR)
    S, U, UtY, ybar, md = fit(Kc, TR, Y[TR])
    res, pred = [], np.zeros((len(TE), len(RATINGS)))
    for j, r in enumerate(RATINGS):
        best = max(range(len(LAMS)), key=lambda k: (-sse[k, j], k))
        p = scores(Kc, TR, TE, S, U, UtY[:, [j]], ybar[[j]], LAMS[best] * md)[:, 0]
        pred[:, j] = p
        const = bool(np.ptp(p) == 0)
        res.append(dict(name=name, model=side['model_identifier'], layer=side['layer_name'], rating=r,
                        n_train=len(TR), n_test=len(TE), lam=float(LAMS[best]), cv_mse=float(sse[best, j] / len(TR)),
                        pearson_r=np.nan if const else float(stats.pearsonr(p, Y[TE, j])[0]),
                        spearman_rho=np.nan if const else float(stats.spearmanr(p, Y[TE, j]).correlation),
                        constant_readout=const))
    np.savez_compressed(os.path.join(args.out_dir, name + '.test.tmp.npz'), rows=TE.astype(np.int32),
                        pred=pred.astype(np.float64), ratings=np.array(RATINGS))
    os.replace(os.path.join(args.out_dir, name + '.test.tmp.npz'), os.path.join(args.out_dir, name + '.test.npz'))
    t = pd.DataFrame(res)
    t['n_nonfinite'] = int(side.get('n_nonfinite', 0))
    t['rows_md5'] = ROWS_MD5
    t['version'] = VERSION
    t['script_md5'] = SCRIPT_MD5
    t['host'] = socket.gethostname()
    t.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    print(f'{name}: ' + ' '.join(f'{d["rating"]}={d["pearson_r"]:.3f}' for d in res) + f' ({time.time() - t0:.1f}s)',
          flush=True)


for g in args.grams:
    score_gram(g)
