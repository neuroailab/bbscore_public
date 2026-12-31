#!/usr/bin/env python3
"""Before-learning paper, Stage 2 photo run (2026-11-30): readouts of FMD, SVRT, Cheng and THINGS from the stored grams.

Rules: bl_score2_rules.json (written before this script and before any of these scores existed); readout cards 2, 5
and 9 of the approved battery page. The ridge is bl_score.py's (functions copied): kernel sub-block in float64, centred
on the fitting rows, float64 eigh (eigenvalues below 0 set to 0), alpha = lam x mean diagonal of the centred fitting
kernel, the 21 lams of phys_scale_v5.py, ties to the larger lam; class targets one-hot over the fitting rows' classes,
centred; count targets centred.

Modes (one gram group each; --grams takes any number of grams of that group, each scored once; a gram whose csv
exists is skipped, so a rerun only does what is missing):
  fmd     grams/fmd/<name>.npy (1,000 x 1,000). Per round split1..split5: 800 train / 200 test, lam by 5-fold CV
          inside the 800 (inner CV below), fit on the 800, accuracy on the 200; plus a line 'mean' = mean of the 5.
  svrt    grams/svrt/<name>.npy (23, 4,000, 4,000), block p = problem p. Per problem, exactly bl_score.py: lam on the
          200 val rows, test_fit (fit on the 1,800) and test_refit (same lam, fit on the 2,000). Never pooled.
  cheng   grams/cheng/<name>.npy (678 x 678) + --items cheng_items.csv.
          ds1, ds2: item = pair, feature f(pic2) - f(pic1) (kernel G22 - G21 - G12 + G11, exact), target 'more'.
          ds4, ds5: item = one picture, target 'more'.
          These four: the item folds of cheng_items.csv; for each fold a readout fitted on the other four folds, lam
          by inner CV inside them; every item tested once.
          ds3: readout from one shown picture to its designed dot count; folds over the 31 shown pictures; pair (a, b)
          judged by a readout fitted on the pictures in neither fold(a) nor fold(b) (5 + 10 readouts), lam by inner CV
          (squared count error); pic2 has more if its predicted count is larger, a tie scores 0.5.
          Per dataset: accuracy; error alignment with people (Spearman rho between people's err_rate and the model's
          wrong-side margin; Pearson r between the model's error and err_rate); accuracy on the test items none of
          whose pictures (by md5) appear in a training item of that readout.
  things  grams/things_raw/<name>.npy (1,854 x 1,854 uncentred X X^T, float64) + --triplets <triplet_dataset folder>.
          Cosine similarity; the model's odd one out = the picture left out of its most similar pair; agreement with
          every regular trial (trainset.txt + validationset.txt; chosen pair first, odd one last; the files index the
          1,854 objects in the order of unique_id.txt = things_rows thing_idx, not the rows' file-name order), a tie
          between most similar pairs splitting the credit; also testset3.txt (1,000 triplets repeated between people): agreement as
          the mean over triplets of the share of people the model agrees with, next to the people's ceiling (mean over
          triplets of the most common answer's share), plus the trial-weighted agreement.
Inner CV (rules 'filled'): folds = np.array_split(np.random.RandomState(42).permutation(n_fit), 5) over the fitting
items in file order; criterion pooled over all held-out items (correct answers, or minus the summed squared count
error); ties to the larger lam; then one fit on all fitting items at that lam.

Writes <out_dir>/<name>.csv (last, by rename) and <out_dir>/<name>.items.npz (per-item results for the bootstrap).
Usage: bl_score2.py --mode fmd|svrt|cheng|things --rows <group>_rows.csv --grams a.npy [b.npy ...] --out_dir <dir>
       [--items cheng_items.csv] [--triplets <folder>]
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
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['fmd', 'svrt', 'cheng', 'things'])
ap.add_argument('--rows', required=True)
ap.add_argument('--grams', nargs='+', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--items', default='')
ap.add_argument('--triplets', default='')
args = ap.parse_args()

# the 21 values of phys_scale_v5.py, written out (as bl_score.py)
LAMS = np.array([1e-06, 3.162277660168379e-06, 1e-05, 3.1622776601683795e-05, 0.0001, 0.00031622776601683794,
                 0.001, 0.0031622776601683794, 0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
                 3.1622776601683795, 10.0, 31.622776601683793, 100.0, 316.22776601683796, 1000.0,
                 3162.2776601683795, 10000.0])
assert len(LAMS) == 21
SCRIPT_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
rows = pd.read_csv(args.rows, dtype=str, keep_default_na=False)
assert (rows['row'].astype(int).values == np.arange(len(rows))).all()
ROWS_MD5 = hashlib.md5(open(args.rows, 'rb').read()).hexdigest()
os.makedirs(args.out_dir, exist_ok=True)


# ---------------- ridge (bl_score.py, copied) ----------------
def centre(K, tr):
    """Centre every row and column of K with the means over the training positions tr."""
    m = K[tr].mean(axis=0)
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


# ---------------- shared pieces ----------------
def targets(y, tr, kind):
    """Training targets and the class list (class) or the count column (count)."""
    if kind == 'class':
        classes = sorted(set(y[tr]))
        return onehot(y[tr], classes), classes
    return y[tr].astype(np.float64)[:, None], None


def inner_cv(K, y, kind):
    """lam index picked by 5-fold CV over the fitting items (K = their kernel, y = their targets); and the path."""
    n = K.shape[0]
    folds = np.array_split(np.random.RandomState(42).permutation(n), 5)
    crit = np.zeros(len(LAMS))
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        Kc = centre(K, tr)
        Y, classes = targets(y, tr, kind)
        S, U, UtY, ybar, md = fit(Kc, tr, Y)
        for k, lam in enumerate(LAMS):
            sc = scores(Kc, tr, f, S, U, UtY, ybar, lam * md)
            if kind == 'class':
                crit[k] += float((np.asarray(classes)[sc.argmax(axis=1)] == y[f]).sum())
            else:
                crit[k] -= float(((sc[:, 0] - y[f].astype(np.float64)) ** 2).sum())
    best = max(range(len(LAMS)), key=lambda k: (crit[k], k))
    return best, crit


def readout(K, tr, te, y, kind, lam):
    """Fit on positions tr of K at lam, scores of positions te (class: n_te x classes; count: n_te)."""
    Kc = centre(K, tr)
    Y, classes = targets(y, tr, kind)
    S, U, UtY, ybar, md = fit(Kc, tr, Y)
    sc = scores(Kc, tr, te, S, U, UtY, ybar, lam * md)
    return (sc, classes) if kind == 'class' else (sc[:, 0], None)


def side_of(gram):
    js = gram[:-4] + '.json'
    if args.mode == 'things':  # the raw gram's facts are in the centred gram's sidecar
        js = os.path.join(os.path.dirname(os.path.dirname(gram)), 'things', os.path.basename(gram)[:-4] + '.json')
    side = json.load(open(js))
    assert int(side['n_rows']) == len(rows), (side['n_rows'], len(rows))
    assert side['rows_md5'] == ROWS_MD5, 'the gram was made from another rows csv'
    return side


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


# ---------------- fmd ----------------
def score_fmd(gram, base):
    G = np.load(gram).astype(np.float64)
    assert G.shape == (len(rows), len(rows)) and np.isfinite(G).all()
    lab = rows['label'].values
    tasks = pd.unique(rows['task'])
    assert len(tasks) == 1, tasks
    res, keep = [], {}
    for r in range(1, 6):
        sp = rows['split%d' % r].values
        assert set(sp) == {'train', 'test'}
        tr, te = np.flatnonzero(sp == 'train'), np.flatnonzero(sp == 'test')
        assert len(tr) == 800 and len(te) == 200
        best, crit = inner_cv(G[np.ix_(tr, tr)], lab[tr], 'class')
        lam = float(LAMS[best])
        idx = np.concatenate([tr, te])
        sc, classes = readout(G[np.ix_(idx, idx)], np.arange(800), np.arange(800, 1000), lab[idx], 'class', lam)
        a = acc(sc, lab[te], classes)
        res.append(dict(base, task=tasks[0], proto='split%d' % r, n_train=800, n_test=200, n_classes=len(classes),
                        lam=lam, acc_cv=crit[best] / 800, acc_test=a,
                        cv_path=' '.join(f'{c / 800:.4f}' for c in crit)))
        keep[f'split{r}__scores'] = sc.astype(np.float32)
        keep[f'split{r}__rows'] = te.astype(np.int32)
        keep[f'split{r}__classes'] = np.asarray(classes)
    res.append(dict(base, task=tasks[0], proto='mean', n_train=800, n_test=200,
                    acc_test=float(np.mean([x['acc_test'] for x in res]))))
    return res, keep


# ---------------- svrt ----------------
def score_svrt(gram, base):
    G = np.load(gram, mmap_mode='r')
    assert G.shape == (23, 4000, 4000), G.shape
    prob = rows['problem'].astype(int).values
    assert (prob == np.repeat(np.arange(1, 24), 4000)).all()
    res, keep = [], {}
    for p in range(1, 24):
        idx = np.arange(4000 * (p - 1), 4000 * p)
        task = f'svrt_p{p:02d}'
        assert (rows['task'].values[idx] == task).all()
        K = np.asarray(G[p - 1], dtype=np.float64)
        assert np.isfinite(K).all()
        s, lab = rows['split_50k'].values[idx], rows['label'].values[idx]
        tr, va, te = (np.flatnonzero(s == k) for k in ('train', 'val', 'test'))
        assert (len(tr), len(va), len(te)) == (1800, 200, 2000), (p, len(tr), len(va), len(te))
        classes = sorted(set(lab[tr]))
        Kc = centre(K, tr)
        S, U, UtY, ybar, md = fit(Kc, tr, onehot(lab[tr], classes))
        val = [acc(scores(Kc, tr, va, S, U, UtY, ybar, lam * md), lab[va], classes) for lam in LAMS]
        best = max(range(len(LAMS)), key=lambda k: (val[k], k))
        lam = float(LAMS[best])
        a_fit = acc(scores(Kc, tr, te, S, U, UtY, ybar, lam * md), lab[te], classes)
        tv = np.concatenate([tr, va])
        sc, classes2 = readout(K, tv, te, lab, 'class', lam)
        a_refit = acc(sc, lab[te], classes2)
        vc = pd.Series(lab[te]).value_counts()
        res.append(dict(base, task=task, proto='50k', n_train=1800, n_val=200, n_test=2000, lam=lam,
                        acc_val=val[best], acc_test_fit=a_fit, acc_test_refit=a_refit,
                        majority_test=float(vc.iloc[0] / len(te)), val_path=' '.join(f'{v:.4f}' for v in val)))
        keep[f'{task}__scores'] = sc.astype(np.float32)
        keep[f'{task}__rows'] = idx[te].astype(np.int32)
        keep[f'{task}__classes'] = np.asarray(classes2)
    return res, keep


# ---------------- cheng ----------------
def people_match(err_rate, margin, model_err):
    rho = stats.spearmanr(err_rate, margin).correlation if np.ptp(margin) > 0 else np.nan
    r = stats.pearsonr(model_err, err_rate)[0] if np.ptp(model_err) > 0 else np.nan
    return float(rho), float(r)


def score_cheng(gram, base):
    G = np.load(gram).astype(np.float64)
    assert G.shape == (len(rows), len(rows)) and np.isfinite(G).all()
    items = pd.read_csv(args.items, dtype=str, keep_default_na=False)
    pmd5 = rows['md5'].values
    res, keep = [], {}
    for ds in ('ds1', 'ds2', 'ds3', 'ds4', 'ds5'):
        it = items[items['subset'] == ds].reset_index(drop=True)
        n = len(it)
        assert n > 0, ds
        p1, p2 = it['pic1_row'].astype(int).values, it['pic2_row'].astype(int).values
        assert (rows['task'].values[p1] == 'cheng_' + ds).all()
        more = it['more'].values
        assert set(more) <= {'0', '1'}
        err_rate = it['err_rate'].astype(float).values
        credit, margin = np.full(n, np.nan), np.full(n, np.nan)
        tested = np.zeros(n, int)
        novel = np.zeros(n, bool)
        lams = []
        if ds != 'ds3':
            if ds in ('ds1', 'ds2'):
                assert (p2 >= 0).all() and (rows['task'].values[p2] == 'cheng_' + ds).all()
                K = G[np.ix_(p2, p2)] - G[np.ix_(p2, p1)] - G[np.ix_(p1, p2)] + G[np.ix_(p1, p1)]
                pics = [{pmd5[a], pmd5[b]} for a, b in zip(p1, p2)]
            else:
                assert (p2 == -1).all()
                K = G[np.ix_(p1, p1)]
                pics = [{pmd5[a]} for a in p1]
            fold = it['fold'].astype(int).values
            for f in sorted(set(fold)):
                te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
                best, _ = inner_cv(K[np.ix_(tr, tr)], more[tr], 'class')
                lam = float(LAMS[best])
                lams.append(lam)
                sc, classes = readout(K, tr, te, more, 'class', lam)
                assert classes == ['0', '1'], classes
                right = (more[te] == '1').astype(int)
                credit[te] = (sc.argmax(axis=1) == right).astype(float)
                margin[te] = sc[np.arange(len(te)), 1 - right] - sc[np.arange(len(te)), right]
                tested[te] += 1
                seen = set().union(*[pics[i] for i in tr])
                novel[te] = [not (pics[i] & seen) for i in te]
            n_read = len(lams)
        else:
            shown = np.flatnonzero((rows['task'].values == 'cheng_ds3') & (rows['role'].values == 'shown'))
            assert len(shown) == 31, len(shown)
            count = rows['label'].astype(float).values
            pf = np.array_split(np.random.RandomState(42).permutation(31), 5)
            fold_of = {}
            for f, pos in enumerate(pf):
                for q in pos:
                    fold_of[int(shown[q])] = f
            assert set(p1) | set(p2) <= set(fold_of), 'a ds3 item uses a picture that is not a shown ds3 picture'
            assert (it['n1'].astype(float).values == count[p1]).all() and (it['n2'].astype(float).values == count[p2]).all()
            assert (count[p1] != count[p2]).all()
            fa_, fb_ = np.array([fold_of[a] for a in p1]), np.array([fold_of[b] for b in p2])
            lo, hi = np.minimum(fa_, fb_), np.maximum(fa_, fb_)
            n_read = 0
            for fa in range(5):
                for fb in range(fa, 5):
                    out = {int(shown[q]) for q in pf[fa]} | {int(shown[q]) for q in pf[fb]}
                    trp = np.array([s for s in shown if int(s) not in out])
                    tep = np.array(sorted(out))
                    best, _ = inner_cv(G[np.ix_(trp, trp)], count[trp], 'count')
                    lam = float(LAMS[best])
                    lams.append(lam)
                    n_read += 1
                    idx = np.concatenate([trp, tep])
                    pred, _ = readout(G[np.ix_(idx, idx)], np.arange(len(trp)), np.arange(len(trp), len(idx)),
                                      count[idx], 'count', lam)
                    ph = dict(zip(tep.tolist(), pred.tolist()))
                    for i in np.flatnonzero((lo == fa) & (hi == fb)):
                        a, b = ph[int(p1[i])], ph[int(p2[i])]
                        hat = 1.0 if b > a else (0.0 if b < a else 0.5)
                        credit[i] = 1.0 - abs(hat - float(more[i]))
                        small, large = (a, b) if count[p1[i]] < count[p2[i]] else (b, a)
                        margin[i] = small - large
                        tested[i] += 1
                        novel[i] = True  # by construction no test picture is in the readout's pictures
        assert (tested == 1).all(), f'{ds}: every item must be tested once'
        rho, r = people_match(err_rate, margin, 1.0 - credit)
        res.append(dict(base, task='cheng_' + ds, n_items=n, acc=float(credit.mean()),
                        n_novel=int(novel.sum()), acc_novel=float(credit[novel].mean()) if novel.any() else np.nan,
                        rho_err_margin=rho, r_err_err=r, n_readouts=n_read,
                        lams=' '.join(f'{x:.1e}' for x in lams)))
        keep[ds + '__items'] = it['item'].values.astype(str)
        keep[ds + '__credit'] = credit.astype(np.float32)
        keep[ds + '__margin'] = margin.astype(np.float32)
        keep[ds + '__novel'] = novel
    return res, keep


# ---------------- things ----------------
TRIP = {}


def load_triplets():
    for k in ('trainset', 'validationset', 'testset3'):
        t = pd.read_csv(os.path.join(args.triplets, k + '.txt'), sep=r'\s+', header=None, dtype=np.int64).values
        assert t.shape[1] == 3 and t.min() >= 0 and t.max() < 1854, k
        TRIP[k] = t
    TRIP['regular'] = np.concatenate([TRIP['trainset'], TRIP['validationset']])
    t3 = TRIP['testset3']
    _, inv = np.unique(np.sort(t3, axis=1), axis=0, return_inverse=True)
    inv = inv.ravel()
    TRIP['t3_inv'] = inv
    nt = inv.max() + 1
    share = np.zeros(nt)
    for g in range(nt):  # the people's ceiling: most common odd one's share per triplet
        _, c = np.unique(t3[inv == g, 2], return_counts=True)
        share[g] = c.max() / c.sum()
    TRIP['t3_ceiling'] = float(share.mean())
    TRIP['md5'] = ' '.join(md5(os.path.join(args.triplets, k + '.txt')) for k in ('trainset', 'validationset',
                                                                                   'testset3'))
    print(f'triplets: regular {len(TRIP["regular"])}, testset3 {len(t3)} trials / {nt} triplets, '
          f'ceiling {TRIP["t3_ceiling"]:.4f}', flush=True)


def credit_of(S, t):
    i, j, k = t[:, 0], t[:, 1], t[:, 2]
    sij, sik, sjk = S[i, j], S[i, k], S[j, k]
    m = np.maximum(np.maximum(sij, sik), sjk)
    nmax = (sij == m).astype(int) + (sik == m) + (sjk == m)
    return (sij == m) / nmax, nmax > 1


def score_things(gram, base):
    if not TRIP:
        ti = rows['thing_idx'].astype(int).values
        assert sorted(ti) == list(range(len(rows))), 'thing_idx must number the rows 0..n-1'
        TRIP['row_of'] = np.argsort(ti)  # row_of[THINGS index] = gram row (rows are in file-name order)
        load_triplets()
    R = np.load(gram)
    assert R.dtype == np.float64 and R.shape == (len(rows), len(rows)) and np.isfinite(R).all()
    d = np.diag(R).copy()
    assert (d > 0).all(), 'a photo with all-zero features'
    S = R / np.sqrt(np.outer(d, d))
    S = S[np.ix_(TRIP['row_of'], TRIP['row_of'])]  # into the THINGS order the triplet files index
    c, tie = credit_of(S, TRIP['regular'])
    c3, _ = credit_of(S, TRIP['testset3'])
    inv = TRIP['t3_inv']
    per = np.bincount(inv, weights=c3) / np.bincount(inv)
    res = [dict(base, task='things_odd_one_out', n_trials=len(c), agree=float(c.mean()), n_tied=int(tie.sum()),
                n_t3_trials=len(c3), n_t3_triplets=len(per), agree_t3=float(per.mean()),
                agree_t3_trial=float(c3.mean()), ceiling_t3=TRIP['t3_ceiling'], triplets_md5=TRIP['md5'])]
    keep = dict(regular_credit_x6=np.rint(c * 6).astype(np.uint8), t3_triplet_agree=per.astype(np.float32))
    return res, keep


# ---------------- main ----------------
SCORE = dict(fmd=score_fmd, svrt=score_svrt, cheng=score_cheng, things=score_things)[args.mode]
if args.mode == 'cheng':
    assert args.items, '--items needed'
if args.mode == 'things':
    assert args.triplets, '--triplets needed'
n_done = n_skip = 0
for gram in args.grams:
    name = os.path.basename(gram)[:-4]
    out = os.path.join(args.out_dir, name + '.csv')
    if os.path.exists(out):
        n_skip += 1
        continue
    t0 = time.time()
    side = side_of(gram)
    base = dict(name=name, model=side['model_identifier'], layer=side['layer_name'])
    res, keep = SCORE(gram, base)
    tmp = os.path.join(args.out_dir, name + '.items.tmp.npz')
    np.savez_compressed(tmp, **keep)
    os.replace(tmp, os.path.join(args.out_dir, name + '.items.npz'))
    t = pd.DataFrame(res)
    t['rows_md5'] = ROWS_MD5
    if args.mode == 'cheng':
        t['items_md5'] = md5(args.items)
    t['n_nonfinite'] = int(side.get('n_nonfinite', 0))
    t['script_md5'] = SCRIPT_MD5
    t['host'] = socket.gethostname()
    t.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    n_done += 1
    print(f'{name}: {len(t)} lines in {time.time() - t0:.1f}s', flush=True)
print(f'### {args.mode}: {n_done} scored, {n_skip} already done')
sys.exit(0)
