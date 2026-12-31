#!/usr/bin/env python3
"""Before-learning paper, battery (2026-11-25): one action-classification video set -> <set>_rows.csv +
<set>_vid.tar (+ .md5) in --out_dir, in the format the video Gram job reads (bl_video_job.sh / bl_video_gram.py:
columns row,path,md5 first; the tar holds the clips at <path>, members in row order).

Rows csv columns: row,path,md5,set,label,class,group,split1,split2,split3,n_frames,fps,height,width,src
  label     0..C-1 (HMDB51: class names sorted; UCF101: the official classInd.txt order, index - 1);
  group     the source video (HMDB51: the clip name before _<class>_; UCF101: <class>_g<NN>); the official splits
            keep a group on one side, the builder checks this;
  split<k>  train / test / none for the official split k (HMDB51 7030 splits: 1 = train, 2 = test, 0 = none;
            UCF101 trainlist0k / testlist0k);
  n_frames, fps, height, width  from decord, the reader of the Gram job;
  src       the member name in the downloaded archive.
Sets:
  hmdb51  hmdb51_org.zip (Hugging Face mirror, commit in hf_commit.txt) + test_train_splits.zip. The zip holds each of
          the 6,766 clips twice, at <class>/<clip> and <class>/<class>/<clip>; the builder checks the two copies have
          the same md5 and keeps one (path <class>/<clip>).
  ucf101  UCF101.rar (official, unpacked by the job with 7z into --src) + UCF101TrainTestSplits-RecognitionTask.zip;
          13,320 clips, path <class>/<clip> (the rar's UCF-101/ prefix dropped).
  ssv2    (added 2026-11-25; the hmdb51 / ucf101 code is unchanged) the lab 40-class Something-Something v2 set (BBScore
          SSV2Pruned) from the bbscore_datasets bucket, in --data/ssv2_pruned with MD5SUMS: ssv2_{train,test}_videos.zip
          + {train,test}_classes_map.csv (filename, class = the original SSv2 class id). 37,433 train + 6,217 test
          clips; path <train|test>/<id>.webm; class = original id; label = its index in BBScore's ORIGINAL_CLASSES
          (sorted ids); group = the clip (SSv2 gives no source grouping); one split only (split1 = the lab's
          train / test); the builder checks no file name is on both sides.
  diving48 (added 2026-11-25) Diving48_rgb.tar.gz (unpacked by the job into --src) + Diving48_V2_{train,test}.json
          + Diving48_vocab.json from the SVCL release. Only the clips the V2 (cleaned) lists label: 15,027 train +
          1,970 test of 18,404; the rest have no V2 label and are left out (counted in the log). path <name>.mp4;
          label = the V2 label (0-47, vocab order); class = the vocab entry joined by '/'; group = the YouTube id
          (name before the last _); one split (split1 = V2 train / test).
Clips shorter than 40 frames are read with repeated frames (round(linspace) repeats indices), the Gram job's rule.
Every clip is read the way the Gram job reads it (decord VideoReader, 40 frames at round(linspace(0, n - 1, 40)),
get_batch); a clip that fails stops the build (the list goes to <set>_probe_fail.csv; no rows csv, no tar).
The archives are data: member names are matched against a strict pattern before use; nothing in them is run.
The tar is plain (the clips are compressed already), fixed mtime and owner, so a rebuild gives the same bytes.

Usage: bl_build_vidcls.py --set hmdb51 --data /bl/data --work /lscratch/work --out_dir /bl/in --ncpu 16
       bl_build_vidcls.py --set ucf101 --data /bl/data --src /lscratch/src/ucf101 --work ... --out_dir ... --ncpu 16
"""
import argparse
import collections
import hashlib
import multiprocessing as mp
import os
import re
import sys
import tarfile
import time
import zipfile

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--set', required=True, choices=['hmdb51', 'ucf101', 'ssv2', 'diving48'])
ap.add_argument('--data', required=True)
ap.add_argument('--src', default='')
ap.add_argument('--work', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--ncpu', type=int, default=1)
ap.add_argument('--frames', type=int, default=40)
args = ap.parse_args()
T0 = time.time()
ROWS = os.path.join(args.out_dir, f'{args.set}_rows.csv')
TAR = os.path.join(args.out_dir, f'{args.set}_vid.tar')
FAIL = os.path.join(args.out_dir, f'{args.set}_probe_fail.csv')
if os.path.exists(ROWS) and os.path.exists(TAR) and os.path.exists(TAR + '.md5'):
    print('done already:', ROWS, TAR)
    sys.exit(0)
SAFE = re.compile(r"[A-Za-z0-9_()\[\]!&+.#;@~-]+")  # characters a clip name may hold (no comma, quote, space, slash)


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---- the clips and the splits ------------------------------------------------------------------------------------
if args.set == 'hmdb51':
    root = os.path.join(args.data, 'hmdb51')
    Z = zipfile.ZipFile(os.path.join(root, 'hmdb51_org.zip'))
    copies = collections.defaultdict(list)  # (class, clip) -> member names
    for n in Z.namelist():
        if n.endswith('/'):
            continue
        m = re.fullmatch(r'([a-z_]+)/(?:([a-z_]+)/)?([^/]+\.avi)', n)
        assert m and (m.group(2) is None or m.group(2) == m.group(1)), f'unexpected member {n!r}'
        assert SAFE.fullmatch(m.group(3)), f'unsafe clip name {n!r}'
        copies[(m.group(1), m.group(3))].append(n)
    assert all(len(v) == 2 for v in copies.values()), collections.Counter(len(v) for v in copies.values())
    classes = sorted({c for c, _ in copies})
    assert len(classes) == 51 and len(copies) == 6766, (len(classes), len(copies))
    os.makedirs(os.path.join(args.work, 'clips'), exist_ok=True)
    recs = []
    for (c, clip), names in sorted(copies.items()):
        a, b = sorted(names, key=len)  # a = <class>/<clip>, b = <class>/<class>/<clip>
        ba, bb = Z.read(a), Z.read(b)
        assert md5_bytes(ba) == md5_bytes(bb), f'the two copies of {a} differ'
        os.makedirs(os.path.join(args.work, 'clips', c), exist_ok=True)
        with open(os.path.join(args.work, 'clips', c, clip), 'wb') as fh:
            fh.write(ba)
        k = clip.rfind('_' + c + '_')
        assert k > 0, f'no _{c}_ in {clip}'
        recs.append(dict(path=f'{c}/{clip}', set='hmdb51', label=classes.index(c), **{'class': c},
                         group=c + '/' + clip[:k], src=a))
    log(f'hmdb51: {len(recs)} clips unpacked, both copies of each equal')
    r = pd.DataFrame(recs)
    S = zipfile.ZipFile(os.path.join(root, 'test_train_splits.zip'))
    code = {'1': 'train', '2': 'test', '0': 'none'}
    for k in (1, 2, 3):
        sp = {}
        for c in classes:
            txt = S.read(f'testTrainMulti_7030_splits/{c}_test_split{k}.txt').decode('ascii')
            for line in txt.splitlines():
                if not line.strip():
                    continue
                clip, v = line.split()
                assert (c, clip) not in sp, f'{c}/{clip} twice in split {k}'
                sp[(c, clip)] = code[v]
        key = list(zip(r['class'], r['path'].str.split('/', n=1).str[1]))
        assert set(sp) == set(key), f'split {k}: {len(set(sp) - set(key))} listed clips not in the zip, ' \
                                    f'{len(set(key) - set(sp))} clips not listed'
        r[f'split{k}'] = [sp[x] for x in key]
        n = r.groupby('class')[f'split{k}'].value_counts().unstack(fill_value=0)
        assert (n['train'] == 70).all() and (n['test'] == 30).all(), n[(n['train'] != 70) | (n['test'] != 30)]
    CLIP_ROOT = os.path.join(args.work, 'clips')
elif args.set == 'ucf101':
    root = os.path.join(args.data, 'ucf101')
    top = os.path.join(args.src, 'UCF-101')
    assert os.path.isdir(top), f'no {top} (the job unpacks UCF101.rar into --src)'
    found = []
    for d, sub, files in os.walk(top):
        for x in sub + files:
            assert not os.path.islink(os.path.join(d, x)), f'link in the unpacked rar: {os.path.join(d, x)}'
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), top)
            assert re.fullmatch(r'[A-Za-z]+/v_[A-Za-z]+_g\d\d_c\d\d\.avi', rel), f'unexpected file {rel!r}'
            assert os.path.isfile(os.path.join(d, f))
            found.append(rel)
    listed = set()
    with open(os.path.join(root, 'UCF101.rar.list')) as fh:
        for line in fh:
            p = line.split()
            if len(p) == 6 and p[2] == '....A' and p[5].endswith('.avi'):
                assert p[5].startswith('UCF-101/')
                listed.add(p[5][len('UCF-101/'):])
    assert set(found) == listed and len(found) == 13320, (len(found), len(listed), len(set(found) ^ listed))
    S = zipfile.ZipFile(os.path.join(root, 'UCF101TrainTestSplits-RecognitionTask.zip'))

    def lines(name):
        return [x.strip() for x in S.read('ucfTrainTestlist/' + name).decode('ascii').splitlines() if x.strip()]

    cind = [x.split() for x in lines('classInd.txt')]
    assert [int(i) for i, _ in cind] == list(range(1, 102)), 'classInd is not 1..101'
    classes = [c for _, c in cind]
    found = sorted(found)
    r = pd.DataFrame(dict(path=found))
    r['class'] = r['path'].str.split('/').str[0]
    assert set(r['class']) == set(classes), set(r['class']) ^ set(classes)
    r['label'] = r['class'].map({c: i for i, c in enumerate(classes)})
    g = r['path'].str.extract(r'_g(\d\d)_c\d\d\.avi$')[0]
    r['group'] = r['class'] + '_g' + g
    r['set'] = 'ucf101'
    r['src'] = 'UCF-101/' + r['path']
    for k in (1, 2, 3):
        tr = {}
        for x in lines(f'trainlist0{k}.txt'):
            p, i = x.split()
            tr[p] = int(i) - 1
        te = set(lines(f'testlist0{k}.txt'))
        assert not (set(tr) & te) and set(tr) | te == set(r['path']), f'split {k} does not cover the clips once'
        assert all(r.loc[r['path'].isin(tr), 'label'].values == [tr[p] for p in r.loc[r['path'].isin(tr), 'path']])
        r[f'split{k}'] = np.where(r['path'].isin(te), 'test', 'train')
    CLIP_ROOT = top
elif args.set == 'diving48':
    import json
    root = os.path.join(args.data, 'diving48')
    top = os.path.join(args.src, 'rgb')
    assert os.path.isdir(top), f'no {top} (the job unpacks Diving48_rgb.tar.gz into --src)'
    found = set()
    for d, sub, files in os.walk(args.src):
        for x in sub + files:
            assert not os.path.islink(os.path.join(d, x)), f'link in the unpacked tar: {os.path.join(d, x)}'
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), args.src)
            assert re.fullmatch(r'rgb/[A-Za-z0-9_-]+_\d{5}\.mp4', rel), f'unexpected file {rel!r}'
            found.add(rel[len('rgb/'):])
    listed = set()
    with open(os.path.join(root, 'Diving48_rgb.tar.gz.list')) as fh:
        for line in fh:
            p = line.split()[-1] if line.strip() else ''
            if p.endswith('.mp4'):
                listed.add(p[len('rgb/'):])
    assert found == listed, (len(found), len(listed), len(found ^ listed))
    vocab = json.load(open(os.path.join(root, 'Diving48_vocab.json')))
    assert len(vocab) == 48
    recs = []
    for split in ('train', 'test'):
        for x in json.load(open(os.path.join(root, f'Diving48_V2_{split}.json'))):
            n = x['vid_name'] + '.mp4'
            assert n in found, f'V2 {split} clip not in the tar: {n}'
            assert 0 <= int(x['label']) < 48 and int(x['start_frame']) == 0, x
            recs.append(dict(path=n, set='diving48', label=int(x['label']), **{'class': '/'.join(vocab[int(x['label'])])},
                             group=x['vid_name'].rsplit('_', 1)[0], split1=split, src='rgb/' + n,
                             v2_end_frame=int(x['end_frame'])))
    r = pd.DataFrame(recs)
    assert r['path'].is_unique, 'a clip is listed twice in V2'
    log(f'diving48: {len(found)} clips in the tar, {len(r)} labelled by V2 ({(r["split1"] == "train").sum()} train, '
        f'{(r["split1"] == "test").sum()} test), {len(found) - len(r)} left out (no V2 label); '
        f'labels used {r["label"].nunique()} of 48')
    CLIP_ROOT = top
else:  # ssv2
    root = os.path.join(args.data, 'ssv2_pruned')
    want = {ln.split()[1]: ln.split()[0] for ln in open(os.path.join(root, 'MD5SUMS')) if ln.strip()}
    for f in ('train_classes_map.csv', 'test_classes_map.csv', 'ssv2_train_videos.zip', 'ssv2_test_videos.zip'):
        assert md5_file(os.path.join(root, f)) == want[f], f'md5 differs from MD5SUMS: {f}'
    ORIG = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 15, 16, 22, 23, 31, 33, 38, 39, 46, 51, 53, 90, 91, 92, 122, 124,
            130, 138, 139, 141, 143, 144, 150, 151, 156, 170, 171, 173]  # BBScore SSV2Pruned.ORIGINAL_CLASSES
    assert ORIG == sorted(set(ORIG)) and len(ORIG) == 40
    recs = []
    for split, csvf, zf in (('train', 'train_classes_map.csv', 'ssv2_train_videos.zip'),
                            ('test', 'test_classes_map.csv', 'ssv2_test_videos.zip')):
        c = pd.read_csv(os.path.join(root, csvf), dtype={'filename': str})
        assert list(c.columns) == ['filename', 'class'] and c['filename'].is_unique, (csvf, list(c.columns))
        Z = zipfile.ZipFile(os.path.join(root, zf))
        names = [i.filename for i in Z.infolist() if not i.is_dir()]
        assert all(re.fullmatch(r'\d+\.webm', n) for n in names), f'unexpected member name in {zf}'
        assert len(names) == len(set(names)) and set(names) == set(c['filename']), \
            f'{zf}: {len(set(names) - set(c["filename"]))} zip files not in the csv, ' \
            f'{len(set(c["filename"]) - set(names))} csv files not in the zip'
        d = os.path.join(args.work, 'clips', split)
        os.makedirs(d, exist_ok=True)
        for n in names:
            with open(os.path.join(d, n), 'wb') as fh:
                fh.write(Z.read(n))
        for n, k in zip(c['filename'], c['class']):
            assert int(k) in ORIG, (n, k)
            recs.append(dict(path=f'{split}/{n}', set='ssv2', label=ORIG.index(int(k)), **{'class': int(k)},
                             group=f'{split}/{n}', split1=split, src=f'{zf}:{n}'))
    r = pd.DataFrame(recs)
    ids = r['path'].str.split('/').str[1]
    both = set(ids[r['split1'] == 'train']) & set(ids[r['split1'] == 'test'])
    assert not both, f'{len(both)} file names in both train and test'
    log(f'ssv2: {len(r)} clips unpacked ({(r["split1"] == "train").sum()} train, {(r["split1"] == "test").sum()} '
        f'test), {r["label"].nunique()} classes, no file name on both sides')
    CLIP_ROOT = os.path.join(args.work, 'clips')
SPLITS = [1] if args.set in ('ssv2', 'diving48') else [1, 2, 3]
for k in SPLITS:
    side = r.groupby('group')[f'split{k}'].agg(lambda s: set(s) - {'none'})
    bad = side[side.map(len) > 1]
    print(f'split{k}: {(r[f"split{k}"] == "train").sum()} train, {(r[f"split{k}"] == "test").sum()} test, '
          f'{(r[f"split{k}"] == "none").sum()} none; source videos on both sides: {len(bad)}', flush=True)


# ---- read every clip as the Gram job does ------------------------------------------------------------------------
def probe(rel):
    import decord
    p = os.path.join(CLIP_ROOT, rel)
    out = dict(path=rel, md5=md5_file(p), n_frames=-1, fps=np.nan, height=-1, width=-1, err='')
    try:
        vr = decord.VideoReader(p, ctx=decord.cpu(0), num_threads=1)
        n = len(vr)
        idx = np.round(np.linspace(0, n - 1, args.frames)).astype(int).tolist()
        fr = vr.get_batch(idx).asnumpy()
        assert fr.shape[0] == args.frames and fr.ndim == 4 and fr.shape[3] == 3, fr.shape
        out.update(n_frames=n, fps=float(vr.get_avg_fps()), height=int(fr.shape[1]), width=int(fr.shape[2]))
    except Exception as e:  # noqa: BLE001 (any reader failure is recorded, then the build stops)
        out['err'] = f'{type(e).__name__}: {e}'.replace(',', ';').replace('\n', ' ')[:300]
    return out


paths = list(r['path'])
assert all(',' not in p and '"' not in p and '\\' not in p and not re.search(r'\s', p) for p in paths)
assert len(set(paths)) == len(paths)
with mp.get_context('fork').Pool(args.ncpu) as pool:
    got = pool.map(probe, paths, chunksize=8)
pr = pd.DataFrame(got)
log(f'probe done: {len(pr)} clips read, {(pr["err"] != "").sum()} failed')
if (pr['err'] != '').any():
    pr[pr['err'] != ''].to_csv(FAIL, index=False)
    print(pr[pr['err'] != ''].head(20).to_string())
    sys.exit(2)
r = r.merge(pr.drop(columns='err'), on='path', how='left', validate='one_to_one')
r = r.sort_values(['label', 'path'], kind='mergesort').reset_index(drop=True)
r.insert(0, 'row', range(len(r)))
cols = ['row', 'path', 'md5', 'set', 'label', 'class', 'group'] + [f'split{k}' for k in SPLITS] + \
       ['n_frames', 'fps', 'height', 'width', 'src']
if args.set == 'diving48':
    cols.insert(cols.index('n_frames'), 'v2_end_frame')
    print('V2 end_frame - decord frame count: min / median / max',
          (r['v2_end_frame'] - r['n_frames']).min(), (r['v2_end_frame'] - r['n_frames']).median(),
          (r['v2_end_frame'] - r['n_frames']).max(), flush=True)
r = r[cols]
dup = r[r.duplicated('md5', keep=False)]
print(f'clips sharing an md5 with another clip: {len(dup)}; md5s on both sides of split1: '
      f'{dup.groupby("md5")["split1"].nunique().gt(1).sum() if len(dup) else 0}', flush=True)
print(f'clips with fewer than {args.frames} frames (read with repeated frames): '
      f'{(r["n_frames"] < args.frames).sum()} of {len(r)}', flush=True)
for c in cols:
    assert not r[c].astype(str).str.contains(',').any(), f'comma in column {c}'

# ---- the tar, then the rows csv (written last) -------------------------------------------------------------------
os.makedirs(args.out_dir, exist_ok=True)
with tarfile.open(TAR + '.tmp', 'w', format=tarfile.PAX_FORMAT) as tf:
    for p in r['path']:
        f = os.path.join(CLIP_ROOT, p)
        ti = tarfile.TarInfo(p)
        ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = os.path.getsize(f), 0o644, 1700000000, 0, 0, '', ''
        with open(f, 'rb') as fh:
            tf.addfile(ti, fh)
TMD5 = md5_file(TAR + '.tmp')
os.replace(TAR + '.tmp', TAR)
with open(TAR + '.md5', 'w') as fh:
    fh.write(f'{TMD5}  {os.path.basename(TAR)}\n')
r.to_csv(ROWS + '.tmp', index=False)
os.replace(ROWS + '.tmp', ROWS)
log(f'{args.set}: {len(r)} clips, {r["label"].nunique()} classes, {r["group"].nunique()} source videos; '
    f'tar {os.path.getsize(TAR) / 2**30:.2f} GB md5 {TMD5}; rows csv md5 {md5_file(ROWS)}')
q = lambda s: ' '.join(f'{x:g}' for x in np.percentile(s, [0, 5, 50, 95, 100]))  # noqa: E731
print('frames  min p5 median p95 max:', q(r['n_frames']))
print('fps     min p5 median p95 max:', q(r['fps']))
print('seconds min p5 median p95 max:', q(r['n_frames'] / r['fps']))
print('size (h x w) counts:', (r['height'].astype(str) + 'x' + r['width'].astype(str)).value_counts().head(8).to_dict())
print('clips per class min / max:', r.groupby('label').size().min(), r.groupby('label').size().max())
