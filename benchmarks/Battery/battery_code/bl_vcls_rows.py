#!/usr/bin/env python3
"""bl_vcls_rows.py v1 (2026-12-14): the scoring rows csv of one action set (HMDB51, UCF101, Diving48, SSv2 lab set).

Readout card 1, choice A (approved by the user 2026-11-25): none of these sets ships validation clips, so 10% of each
training split is held out as validation, keeping the clips cut from one source video together (column group: UCF101
<class>_g<NN>, HMDB51 the source video, Diving48 the YouTube id; SSv2 has no source ids, its group is the clip itself,
so the hold-out is at random). Seed 42. Stored as new columns; the clips and every other column stay as they are.

Rule, per official split k (columns split1 [, split2, split3] of bl_build_vidcls.py, values train / test / none):
  the training groups of split k, sorted by name, are put in the order of np.random.RandomState(42).permutation; the
  groups move to val in that order until the val clips reach ceil(10% of the training clips of split k).
Added columns: task (= the set name, one task per set) and split_s<k> = train / val / test / none, the columns
bl_score.py reads (protocol s<k>; HMDB51 and UCF101 report the mean over s1-s3, the card's rule).
The rows csv is the one the video Gram job reads too (bl_score.py checks the Gram was made from this exact file).
Checks: row = 0..N-1; no group on two sides (train / val / test) of a split; val share printed per split.

Usage: bl_vcls_rows.py --rows <set>_rows.csv --set <set> --out <set>_rows_v1.csv
"""
import argparse
import hashlib
import math
import os

import numpy as np
import pandas as pd

VERSION = 'bl_vcls_rows.py v1'
ap = argparse.ArgumentParser()
ap.add_argument('--rows', required=True)
ap.add_argument('--set', required=True, choices=['hmdb51', 'ucf101', 'diving48', 'ssv2'])
ap.add_argument('--out', required=True)
args = ap.parse_args()

r = pd.read_csv(args.rows, dtype=str, keep_default_na=False)
assert (r['row'].astype(int).values == np.arange(len(r))).all(), 'row is not 0..N-1'
assert (r['set'] == args.set).all(), 'set column differs from --set'
assert 'task' not in r.columns and not any(c.startswith('split_') for c in r.columns), 'already has scoring columns'
ks = [k for k in (1, 2, 3) if f'split{k}' in r.columns]
want = [1] if args.set in ('diving48', 'ssv2') else [1, 2, 3]
assert ks == want, (ks, want)
r['task'] = args.set
for k in ks:
    sp = r[f'split{k}'].values
    assert set(sp) <= {'train', 'test', 'none'}, set(sp)
    tr = sp == 'train'
    groups = np.array(sorted(set(r['group'].values[tr])))
    order = groups[np.random.RandomState(42).permutation(len(groups))]
    size = r.loc[tr].groupby('group').size()
    goal = math.ceil(0.1 * tr.sum())
    val, n = set(), 0
    for g in order:
        if n >= goal:
            break
        val.add(g)
        n += int(size[g])
    new = np.where(tr & r['group'].isin(val).values, 'val', sp)
    r[f'split_s{k}'] = new
    side = r[new != 'none'].groupby('group')[f'split_s{k}'].nunique()
    assert (side == 1).all(), f'split {k}: {int((side > 1).sum())} groups on two sides'
    c = pd.Series(new).value_counts()
    print(f'{args.set} split{k}: train {c.get("train", 0)} val {c.get("val", 0)} test {c.get("test", 0)} '
          f'none {c.get("none", 0)}; val = {c.get("val", 0) / tr.sum():.4f} of the training clips, '
          f'{len(val)} of {len(groups)} groups; classes in val {r.loc[new == "val", "label"].nunique()}, '
          f'in train {r.loc[new == "train", "label"].nunique()}, in test {r.loc[new == "test", "label"].nunique()}',
          flush=True)
tmp = args.out + '.tmp'
r.to_csv(tmp, index=False)
os.replace(tmp, args.out)
print(f'wrote {args.out} ({len(r)} rows) md5 {hashlib.md5(open(args.out, "rb").read()).hexdigest()} '
      f'from {os.path.basename(args.rows)} md5 {hashlib.md5(open(args.rows, "rb").read()).hexdigest()} ({VERSION})')
