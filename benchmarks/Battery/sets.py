"""The battery: every task set scored on the 574 analysed networks, one BBScore benchmark per entry of BENCHMARKS.

Data (all in the public bucket gs://bbscore_datasets, read anonymously over https; the byte size and md5 of every
object are in bucket_objects.csv and are checked after each download):
  photo sets   <set>/<set>_img.tar (+ .tar.md5) and <set>/<set>_rows.csv; a few extra tables (cheng_items.csv,
               mvh_people.csv). The rows csv lists every picture (row, path, md5, task, label, splits ...).
  video sets   <set>/<set>_vid.tar (+ .tar.md5) and <set>/<set>_rows.csv. SSv2 is rebuilt from the lab's SSV2_pruned
               folder by battery_code/bl_build_vidcls.py; the rebuilt rows csv and tar must have the md5s below.
  Physion      BBScore's own Physion data classes (they fetch their own files), read by phys_scale_v4.py.

Rows a benchmark scores with (SCORING_ROWS_MD5): most are the bucket rows file unchanged. Two kinds are derived:
  lamem        lamem/lamem_rows.csv still holds 43 placeholder rows (picture md5 LAMEM_DROP_MD5); the stored runs
               dropped them and renumbered the rows (lamem_fix_rows below). That result, md5 503ed7b3..., is in the
               bucket as lamem/lamem_rows_fixed.csv (LAMEM_FIXED_OBJECT), and the runner scores with it.
  action sets  battery_code/bl_vcls_rows.py adds the scoring columns (task, split_s1..) to the bucket rows file.
The video Gram is made from the same rows file the scorer reads (the scorers check this by md5).
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, 'battery_code')
BUCKET_URL = 'https://storage.googleapis.com/bbscore_datasets/'


def _objects():
    with open(os.path.join(HERE, 'bucket_objects.csv'), newline='') as fh:
        return {r['object']: (int(r['bytes']), r['md5']) for r in csv.DictReader(fh)}


OBJECTS = _objects()  # object -> (bytes, md5)

LAMEM_DROP_MD5 = 'ab107e6f8b9a153d9e5a404c952c59c6'
# = lamem_fix_rows(lamem/lamem_rows.csv), md5 503ed7b3...
LAMEM_FIXED_OBJECT = 'lamem/lamem_rows_fixed.csv'

# md5 of the rows file each set is scored with (after the fixes above); None = the bucket rows file as it is
SCORING_ROWS_MD5 = {
    'lamem': '503ed7b3b535eaf03279f89fd3ab416e',
    'hmdb51': 'e60a3e7e8ea580779aee121f93e94607',
    'ucf101': 'bf3933ea3bb7beda54939e165d82b752',
    'diving48': 'e7b9d1397d4f559da8d7f2c6d47b5ba6',
    'ssv2': '379d493dd3838be7ba75012055c320c9',
}

# SSv2: the four SSV2_pruned files, and what bl_build_vidcls.py must make from them
SSV2_SOURCE = ['SSV2_pruned/train_classes_map.csv', 'SSV2_pruned/test_classes_map.csv',
               'SSV2_pruned/ssv2_train_videos.zip', 'SSV2_pruned/ssv2_test_videos.zip']
SSV2_BUILT = {'ssv2_rows.csv': (6093301, '3508f4fd8d7c39d0fcdfd78339381677'),
              'ssv2_vid.tar': (3980544000, '5034b02b8c5342dd9e18e0ec9811f1af')}

PHOTO_SETS = ['vtab_natural', 'vtab_specialized', 'vtab_structured', 'cifar10h', 'aircraft', 'fmd', 'cheng', 'things',
              'svrt', 'pf14', 'lamem', 'iraven', 'imnet', 'objectnet', 'mvh']
VIDEO_SETS = ['intphys2_main', 'grasp_l2', 'isik',
              'hmdb51', 'ucf101', 'diving48', 'ssv2']
EXTRA_OBJECTS = {'cheng': ['cheng/cheng_items.csv'],
                 'mvh': ['mvh/mvh_people.csv']}

# Benchmarks. kind:
#   gram    photo gram group (bl_photo_run_v9.py), then the scorer named in 'scorer' on the stored gram
#   kernel  photo kernel group (bl_photo_run_v9.py scores it itself; k_imnet then bl_score_imx.py for ObjectNet / mvh)
#   video   video Gram (bl_video_gram_v6.py), then bl_vscore.py / bl_vscore_isik.py
#   action  video Gram, then bl_score_v3.py (headline: acc_test_refit, the mean over the official splits)
#   physion phys_scale_v4.py on one Physion benchmark (headline: gt_accuracy of method 'ridge')
# 'set' is the name in the long result table (bl_collect_tasks3.py), 'data' the sets whose files are needed.
BENCHMARKS = {}
for _g in ('vtab_natural', 'vtab_specialized', 'vtab_structured', 'cifar10h', 'aircraft'):
    BENCHMARKS[f'Battery_{_g}'] = dict(
        kind='gram', group=_g, scorer='bl_score', set=_g, data=[_g])
for _g in ('fmd', 'svrt', 'cheng', 'things'):
    BENCHMARKS[f'Battery_{_g}'] = dict(
        kind='gram', group=_g, scorer='bl_score2', set=_g, data=[_g])
BENCHMARKS['Battery_pathfinder14'] = dict(
    kind='kernel', group='k_pf14', set='pathfinder14', data=['pf14'])
BENCHMARKS['Battery_lamem'] = dict(
    kind='kernel', group='k_lamem', set='lamem', data=['lamem'])
BENCHMARKS['Battery_iraven'] = dict(
    kind='kernel', group='k_iraven', set='iraven', data=['iraven'])
BENCHMARKS['Battery_objectnet'] = dict(kind='kernel', group='k_imnet', set='objectnet',
                                       data=['imnet', 'objectnet', 'mvh'])
BENCHMARKS['Battery_mvh'] = dict(
    kind='kernel', group='k_imnet', set='mvh', data=['imnet', 'objectnet', 'mvh'])
BENCHMARKS['Battery_intphys2'] = dict(kind='video', vset='intphys2_main', scorer='bl_vscore', set='intphys2_main',
                                      data=['intphys2_main'])
BENCHMARKS['Battery_grasp'] = dict(kind='video', vset='grasp_l2', scorer='bl_vscore', set='grasp_l2',
                                   data=['grasp_l2'])
BENCHMARKS['Battery_isik'] = dict(
    kind='video', vset='isik', scorer='bl_vscore_isik', set='isik', data=['isik'])
for _s, _protos in (('hmdb51', ['s1', 's2', 's3']), ('ucf101', ['s1', 's2', 's3']), ('diving48', ['s1']),
                    ('ssv2', ['s1'])):
    BENCHMARKS[f'Battery_{_s}'] = dict(
        kind='action', vset=_s, protos=_protos, set=_s, data=[_s])
for _k in ('Contact', 'IntraContact', 'Placement', 'IntraPlacement'):
    for _f in ('Detection', 'Prediction'):
        BENCHMARKS[f'Battery_Physion{_k}{_f}'] = dict(kind='physion', kinds=_k, family=_f,
                                                      set=f'Physion{_k}{_f}', data=[])

# networks run in full float32 by the stored runs (photo: bl_fp32_run_v2.py; video: --fp32)
FP32_MODELS = {'s3d-HT100', 'twin_s3d-HT100'}


def is_controlled_zoo(model):
    return model.startswith('gokce__') or model.startswith('vz__')


def stored_layers(model):
    """The layers of `model` that the battery scored: layers_main.csv (127 main-zoo networks, 803 layers, with the
    zoo table's width as a hint) or the controlled-zoo table (447 networks, 4 layers each). [(layer, d_hint), ...]"""
    if is_controlled_zoo(model):
        from models.controlled_zoo.loaders import LAYERS
        return [(l, 0) for l in LAYERS[model]]
    out = []
    with open(os.path.join(CODE, 'layers_main.csv'), newline='') as fh:
        for m, l, d in csv.reader(fh):
            if m == model:
                out.append((l, int(d)))
    return out


def lamem_fix_rows(src, dst):
    """How lamem/lamem_rows_fixed.csv was made from lamem/lamem_rows.csv (kept as the record; the runner fetches the
    fixed file): drop the rows whose picture md5 (third column) is LAMEM_DROP_MD5 and renumber the first column
    0..N-1; every other byte as in the bucket file (the lab rule was this awk:
    awk -F, -v OFS=, 'NR==1{print;next} $3!="ab107e..."{$1=n++; print}')."""
    n = 0
    with open(src, 'r', newline='') as fi, open(dst, 'w', newline='') as fo:
        fo.write(fi.readline())
        for line in fi:
            body = line[:-1] if line.endswith('\n') else line
            f = body.split(',')
            if f[2] == LAMEM_DROP_MD5:
                continue
            f[0] = str(n)
            n += 1
            fo.write(','.join(f) + '\n')
    return n
