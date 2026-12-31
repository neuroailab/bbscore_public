#!/usr/bin/env python3
"""Before-learning paper, Stage 2 photo run (2026-12-01): gather every per-layer task score that exists so far into
one long table, for the VG explorer page (user: "add the tasks ... show only the layers that finished so far").

Reads only score files that exist (a layer without a score is simply absent), so it can run at any time.
One value per (layer, set, task, metric). Never pools: each VTAB task, SVRT problem, Cheng dataset, model-vs-human
subset and I-RAVEN configuration is its own row.

  set                    task                      metric          value (column of the scorer's csv)
  vtab_natural/_spec./_struct., cifar10h, aircraft  each task       acc             acc_test_refit (bl_score.py; as the Stage 1 report)
  svrt                   each of the 23 problems   acc             acc_test_refit
  fmd                    fmd                       acc             acc_test of the line proto == 'mean' (mean of 5 rounds)
  cheng                  cheng_ds1..ds5            acc             acc
                                                   err_align       rho_err_margin (people's error rate vs wrong-side margin)
  things                 things_odd_one_out        agree           agree (all regular trials)
                                                   agree_t3        agree_t3 (testset3, per-triplet share of people)
  objectnet              objectnet                 acc             acc, route 'fit' (rules: fit = headline)
  mvh                    each of the 17 subsets    acc             acc, route 'fit'
                                                   err_consistency kappa, route 'fit'
                         cue-conflict              shape_bias      shape_bias, route 'fit'
  pathfinder14           pathfinder14              acc             test_refit of scores/k_pf14 (as bl_score.py)
  lamem                  lamem                     spearman        test_refit of scores/k_lamem (Spearman, as bl_score.py regress)
  iraven                 each of the 7 configs     acc             mean of right_refit over that config's test items
                                                                   (scores/k_iraven/<name>.items.npz; config = item
                                                                   name before '/'; the pooled mean is asserted equal to
                                                                   the csv's test_refit)
Video sets (v3, optional third argument = the video run folder, scores in <video dir>/scores/<set>/):
  intphys2_main, grasp_l2  each condition          pair_acc        pair_acc of bl_vscore.py v2 (n = pairs); the pooled
                                                                   'all' line is not listed (conditions are never pooled)
  isik                   each of the 12 ratings    pearson_r       pearson_r of bl_vscore_isik.py v1 (n = 50 test clips)
ImageNet (k_imnet) itself is not listed: it has no test split here (its val accuracy picked the penalty).

Usage: bl_collect_tasks.py <photo dir> <out csv> [<video dir>] (writes <out csv> by rename, plus <out csv>.counts.txt)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

VERSION = 'bl_collect_tasks.py v3'  # v2: per-process temp names; v3: LaMem + video sets (2026-12-01)
P, OUT = sys.argv[1], sys.argv[2]
VD = sys.argv[3] if len(sys.argv) > 3 else None
S = os.path.join(P, 'scores')
recs = []


def add(model, layer, name, set_, task, metric, value, n):
    recs.append((model, layer, name, set_, task, metric, float(value), int(n)))


def read(path):
    try:
        return pd.read_csv(path)
    except Exception as e:  # a file being written is renamed in place, so a read error is a real problem: report it
        print(f'[collect] cannot read {path}: {e}', flush=True)
        return None


# 1. bl_score.py sets
for g in ('vtab_natural', 'vtab_specialized', 'vtab_structured', 'cifar10h', 'aircraft'):
    for f in sorted(glob.glob(os.path.join(S, g, '*.csv'))):
        t = read(f)
        if t is None:
            continue
        assert t['proto'].nunique() == 1, (f, t['proto'].unique())
        for _, r in t.iterrows():
            add(r['model'], r['layer'], r['name'], g, r['task'], 'acc', r['acc_test_refit'], r['n_test'])

# 2. bl_score2.py sets
for f in sorted(glob.glob(os.path.join(S, 'svrt', '*.csv'))):
    t = read(f)
    if t is None:
        continue
    assert len(t) == 23, f
    for _, r in t.iterrows():
        add(r['model'], r['layer'], r['name'], 'svrt', r['task'], 'acc', r['acc_test_refit'], r['n_test'])
for f in sorted(glob.glob(os.path.join(S, 'fmd', '*.csv'))):
    t = read(f)
    if t is None:
        continue
    r = t[t['proto'] == 'mean']
    assert len(r) == 1, f
    r = r.iloc[0]
    add(r['model'], r['layer'], r['name'], 'fmd', r['task'], 'acc', r['acc_test'], 1000)
for f in sorted(glob.glob(os.path.join(S, 'cheng', '*.csv'))):
    t = read(f)
    if t is None:
        continue
    assert len(t) == 5, f
    for _, r in t.iterrows():
        add(r['model'], r['layer'], r['name'], 'cheng', r['task'], 'acc', r['acc'], r['n_items'])
        add(r['model'], r['layer'], r['name'], 'cheng', r['task'], 'err_align', r['rho_err_margin'], r['n_items'])
for f in sorted(glob.glob(os.path.join(S, 'things', '*.csv'))):
    t = read(f)
    if t is None:
        continue
    assert len(t) == 1, f
    r = t.iloc[0]
    add(r['model'], r['layer'], r['name'], 'things', r['task'], 'agree', r['agree'], r['n_trials'])
    add(r['model'], r['layer'], r['name'], 'things', r['task'], 'agree_t3', r['agree_t3'], r['n_t3_triplets'])

# 3. readouts (kernel csvs carry model + layer; also the name map for the ObjectNet / model-vs-human lines)
ML = {}
for g in ('k_imnet', 'k_iraven', 'k_pf14', 'k_lamem'):
    for f in sorted(glob.glob(os.path.join(S, g, '*.csv'))):
        t = read(f)
        if t is None:
            continue
        assert len(t) == 1, f
        r = t.iloc[0]
        ML[r['name']] = (r['model'], r['layer'])
        if g == 'k_pf14':
            add(r['model'], r['layer'], r['name'], 'pathfinder14', 'pathfinder14', 'acc', r['test_refit'],
                r['n_test_scored'])
        if g == 'k_lamem':
            add(r['model'], r['layer'], r['name'], 'lamem', 'lamem', 'spearman', r['test_refit'],
                r['n_test_scored'])
        if g == 'k_iraven':
            zp = f[:-4] + '.items.npz'
            if not os.path.exists(zp):  # csv seen before its items file: pick it up next time
                print(f'[collect] no items file yet {zp}', flush=True)
                continue
            z = np.load(zp, allow_pickle=False)
            items, right = z['test_items'].astype(str), z['right_refit'].astype(np.float64)
            assert len(items) == len(right) == int(r['n_test_scored']), f
            assert abs(right.mean() - float(r['test_refit'])) < 1e-9, (f, right.mean(), r['test_refit'])
            cfg = np.array([s.split('/')[0] for s in items])
            for c in sorted(set(cfg)):
                m = cfg == c
                add(r['model'], r['layer'], r['name'], 'iraven', c, 'acc', right[m].mean(), m.sum())
for f in sorted(glob.glob(os.path.join(S, 'objectnet_mvh', '*.csv'))):
    t = read(f)
    if t is None:
        continue
    t = t[t['route'] == 'fit']
    nm = t['name'].iloc[0]
    if nm not in ML:
        print(f'[collect] no k_imnet csv for {nm}', flush=True)
        continue
    model, layer = ML[nm]
    for _, r in t.iterrows():
        if r['set'] == 'objectnet':
            add(model, layer, nm, 'objectnet', 'objectnet', 'acc', r['acc'], r['n'])
        else:
            add(model, layer, nm, 'mvh', r['subset'], 'acc', r['acc'], r['n'])
            add(model, layer, nm, 'mvh', r['subset'], 'err_consistency', r['kappa'], r['n_people'])
            if r['subset'] == 'cue-conflict':
                add(model, layer, nm, 'mvh', r['subset'], 'shape_bias', r['shape_bias'], r['n_sb'])

# 4. video sets (v3)
if VD is not None:
    VS = os.path.join(VD, 'scores')
    for g in ('intphys2_main', 'grasp_l2'):
        for f in sorted(glob.glob(os.path.join(VS, g, '*.csv'))):
            t = read(f)
            if t is None:
                continue
            t = t[t['condition'] != 'all']  # the pooled line is never a result
            assert len(t) >= 1 and (t['n_pairs'] > 0).all(), f
            for _, r in t.iterrows():
                add(r['model'], r['layer'], r['name'], g, r['condition'], 'pair_acc', r['pair_acc'], r['n_pairs'])
    for f in sorted(glob.glob(os.path.join(VS, 'isik', '*.csv'))):
        t = read(f)
        if t is None:
            continue
        assert len(t) == 12, f
        for _, r in t.iterrows():
            add(r['model'], r['layer'], r['name'], 'isik', r['rating'], 'pearson_r', r['pearson_r'], r['n_test'])

T = pd.DataFrame(recs, columns=['model', 'layer', 'name', 'set', 'task', 'metric', 'value', 'n'])
assert not T.duplicated(['model', 'layer', 'set', 'task', 'metric']).any()
TMP = f'{OUT}.{os.uname().nodename}.{os.getpid()}.tmp'
T.to_csv(TMP, index=False, float_format='%.10g')
os.replace(TMP, OUT)
c = T.groupby(['set', 'task', 'metric']).size()
with open(TMP, 'w') as fh:
    fh.write(f'{VERSION}  {pd.Timestamp.now("UTC"):%Y-%m-%dT%H:%M}Z  rows {len(T)}  layers {T["name"].nunique()}\n')
    fh.write(c.to_string() + '\n')
os.replace(TMP, OUT + '.counts.txt')
print(f'[collect] {VERSION}: {len(T)} rows, {T["name"].nunique()} layers, {len(c)} task columns -> {OUT}', flush=True)
