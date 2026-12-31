#!/usr/bin/env python3
"""Before-learning paper, Stage 2 photo run (2026-11-30): ObjectNet and model-vs-human scores from the ImageNet readout.

Rules: bl_score2_rules.json (written before this script and before any of these scores existed); readout card 4 A.
Input: the k_imnet readout's <name>.extra.npz (bl_photo_run.py): classes (ImageNet class indices as strings, the
readout's column order), set (objectnet / mvh), set_rows (row of objectnet_rows.csv / mvh_rows.csv), scores_fit
(the readout fitted on the 45,000 train photos, lam picked on the 5,000 val photos: the headline) and scores_refit
(same lam, fitted on all 50,000: reported).

ObjectNet: headline = top-1 among the 125 ImageNet classes that map to ObjectNet's 113 classes (correct if the top
class is one of the photo's mapped classes; no ImageNet class maps to two ObjectNet classes, asserted); top-1 over
all 1,000 classes next to it (correct if the top class is one of the photo's mapped classes).
model-vs-human, per subset (17, never pooled): each of the 16 classes takes the mean score of its ImageNet classes
(mvh_rows imnet_idx, asserted the same for every row of a class); decision = the top of the 16. accuracy (correct =
the photo's category; cue-conflict: the shape category); error consistency with people (Geirhos et al. 2020 kappa,
per person of the subset on that person's trials, mean over people; a person whose expected agreement is 1 is skipped
and counted; a person's 'na' answer counts as wrong); cue-conflict shape bias on the photos whose shape and texture
differ: shape hits / (shape hits + texture hits), next to the people's value from the same photos and trials.

Writes <out_dir>/<name>.csv (last, by rename) and <out_dir>/<name>.items.npz (decisions per row).
Usage: bl_score_imx.py --extras a.extra.npz [b.extra.npz ...] --objectnet_rows objectnet_rows.csv
       --mvh_rows mvh_rows.csv --mvh_people mvh_people.csv --out_dir <dir>
"""
import argparse
import hashlib
import os
import socket
import sys
import time

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--extras', nargs='+', required=True)
ap.add_argument('--objectnet_rows', required=True)
ap.add_argument('--mvh_rows', required=True)
ap.add_argument('--mvh_people', required=True)
ap.add_argument('--out_dir', required=True)
args = ap.parse_args()
SCRIPT_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
os.makedirs(args.out_dir, exist_ok=True)


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def idx_set(s):
    return [int(x) for x in s.split('|')]


# ---------------- ObjectNet ----------------
on = pd.read_csv(args.objectnet_rows, dtype=str, keep_default_na=False)
assert (on['row'].astype(int).values == np.arange(len(on))).all()
on_sets = [idx_set(s) for s in on['imnet_idx'].values]
owner = {}
for cl, s in zip(on['class'].values, on_sets):
    for c in s:
        assert owner.setdefault(c, cl) == cl, f'ImageNet class {c} maps to two ObjectNet classes'
ON_MAPPED = np.array(sorted(owner))
assert len(ON_MAPPED) == 125 and on['class'].nunique() == 113, (len(ON_MAPPED), on['class'].nunique())
ON_HIT = np.zeros((len(on), 1000), bool)  # row r, ImageNet class c: c is one of row r's mapped classes
for r, s in enumerate(on_sets):
    ON_HIT[r, s] = True

# ---------------- model-vs-human ----------------
mv = pd.read_csv(args.mvh_rows, dtype=str, keep_default_na=False)
assert (mv['row'].astype(int).values == np.arange(len(mv))).all()
CATS = sorted(set(mv['category']))
assert len(CATS) == 16, CATS
cat_map = {}
for cat, lab, s in zip(mv['category'].values, mv['label'].values, mv['imnet_idx'].values):
    assert cat_map.setdefault(cat, s) == s, f'{cat}: two ImageNet maps'
    assert CATS[int(lab)] == cat, (cat, lab)
CAT_COLS = [idx_set(cat_map[c]) for c in CATS]
SUBSETS = sorted(set(mv['subset']))
assert len(SUBSETS) == 17, SUBSETS
mv_cat = mv['category'].values
cc = mv['subset'].values == 'cue-conflict'
assert set(mv['texture'].values[cc]) <= set(CATS)
SB_ROWS = np.flatnonzero(cc & (mv['texture'].values != mv_cat))
pe = pd.read_csv(args.mvh_people, dtype=str, keep_default_na=False)
pe_row = pe['row'].astype(int).values
assert (pe['category'].values == mv_cat[pe_row]).all() and (pe['subset'].values == mv['subset'].values[pe_row]).all()
assert set(pe['object_response']) <= set(CATS) | {'na'}
pe_right = pe['object_response'].values == pe['category'].values
pe_resp = pe['object_response'].values


def shape_bias(resp, shape, texture):
    s, t = int((resp == shape).sum()), int((resp == texture).sum())
    return (s / (s + t) if s + t else np.nan), s, t


m = np.isin(pe_row, SB_ROWS)
PEOPLE_SB, _, _ = shape_bias(pe_resp[m], mv_cat[pe_row[m]], mv['texture'].values[pe_row[m]])
INPUT_MD5 = ' '.join(md5(p) for p in (args.objectnet_rows, args.mvh_rows, args.mvh_people))
print(f'ObjectNet {len(on)} photos, {len(ON_MAPPED)} mapped ImageNet classes; mvh {len(mv)} photos, '
      f'{len(SUBSETS)} subsets, {len(pe)} trials; people shape bias {PEOPLE_SB:.4f} ({len(SB_ROWS)} photos)',
      flush=True)


def kappa_mean(subset, dec):
    """Mean over the subset's people of Cohen's kappa between the model's and the person's right/wrong."""
    ks, skipped = [], 0
    sel = pe['subset'].values == subset
    for subj in sorted(set(pe['subj'].values[sel])):
        t = np.flatnonzero(sel & (pe['subj'].values == subj))
        mr = dec[pe_row[t]] == mv_cat[pe_row[t]]
        hr = pe_right[t]
        pm, ph = mr.mean(), hr.mean()
        c_exp = pm * ph + (1 - pm) * (1 - ph)
        if c_exp == 1:
            skipped += 1
            continue
        ks.append(((mr == hr).mean() - c_exp) / (1 - c_exp))
    return (float(np.mean(ks)) if ks else np.nan), len(ks), skipped


n_done = n_skip = 0
for ex in args.extras:
    name = os.path.basename(ex)[:-len('.extra.npz')]
    out = os.path.join(args.out_dir, name + '.csv')
    if os.path.exists(out):
        n_skip += 1
        continue
    t0 = time.time()
    z = np.load(ex, allow_pickle=False)
    cls = np.array([int(c) for c in z['classes']])
    assert sorted(cls) == list(range(1000)), 'the readout must have all 1,000 classes'
    col = np.empty(1000, int)
    col[cls] = np.arange(1000)  # col[c] = the score column of ImageNet class c
    st, sr = z['set'].astype(str), z['set_rows'].astype(int)
    o, v = st == 'objectnet', st == 'mvh'
    assert (o | v).all()
    assert (np.sort(sr[o]) == np.arange(len(on))).all() and (np.sort(sr[v]) == np.arange(len(mv))).all()
    res, keep = [], {}
    for route in ('fit', 'refit'):
        sc = z['scores_' + route]
        assert sc.shape == (len(st), 1000) and np.isfinite(sc).all()
        # ObjectNet
        so = np.empty((len(on), 1000), np.float64)
        so[sr[o]] = sc[o][:, col]  # rows in objectnet_rows order, columns in ImageNet class order
        top_m = ON_MAPPED[so[:, ON_MAPPED].argmax(axis=1)]
        top_a = so.argmax(axis=1)
        r_ = np.arange(len(on))
        res.append(dict(name=name, set='objectnet', subset='', route=route, n=len(on),
                        acc=float(ON_HIT[r_, top_m].mean()), acc_all1000=float(ON_HIT[r_, top_a].mean())))
        keep[f'objectnet__{route}__top_mapped'] = top_m.astype(np.int16)
        keep[f'objectnet__{route}__top_all'] = top_a.astype(np.int16)
        # model-vs-human
        sv = np.empty((len(mv), 1000), np.float64)
        sv[sr[v]] = sc[v][:, col]
        s16 = np.stack([sv[:, cs].mean(axis=1) for cs in CAT_COLS], axis=1)
        dec = np.asarray(CATS)[s16.argmax(axis=1)]
        keep[f'mvh__{route}__decision'] = s16.argmax(axis=1).astype(np.int8)
        for sub in SUBSETS:
            rr = np.flatnonzero(mv['subset'].values == sub)
            k, nk, nskip = kappa_mean(sub, dec)
            line = dict(name=name, set='mvh', subset=sub, route=route, n=len(rr),
                        acc=float((dec[rr] == mv_cat[rr]).mean()), kappa=k, n_people=nk, n_people_skipped=nskip)
            if sub == 'cue-conflict':
                sb, s, t = shape_bias(dec[SB_ROWS], mv_cat[SB_ROWS], mv['texture'].values[SB_ROWS])
                line.update(shape_bias=sb, shape_hits=s, texture_hits=t, n_sb=len(SB_ROWS), people_shape_bias=PEOPLE_SB)
            res.append(line)
    tmp = os.path.join(args.out_dir, name + '.items.tmp.npz')
    np.savez_compressed(tmp, **keep)
    os.replace(tmp, os.path.join(args.out_dir, name + '.items.npz'))
    t = pd.DataFrame(res)
    t['extra_md5'] = md5(ex)
    t['inputs_md5'] = INPUT_MD5
    t['script_md5'] = SCRIPT_MD5
    t['host'] = socket.gethostname()
    t.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    n_done += 1
    print(f'{name}: objectnet fit {res[0]["acc"]:.4f} (all 1000 {res[0]["acc_all1000"]:.4f}) in '
          f'{time.time() - t0:.1f}s', flush=True)
print(f'### imx: {n_done} scored, {n_skip} already done')
sys.exit(0)
