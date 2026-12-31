"""Runs one battery benchmark for one network: fetch and check the data, then the scripts that made every stored
battery score (battery_code/, byte for byte, md5s in battery_code/MD5SUMS), then the stored headline rules.

Folders (data home = BBScore's $SCIKIT_LEARN_DATA; the battery folder is <data home>/Battery, or $BBS_BATTERY_DATA):
  in/<set>/        downloaded objects (each checked against bucket_objects.csv: byte size and md5)
  rows/<set>_rows.csv  the rows file the set is scored with (sets.SCORING_ROWS_MD5)
  img/<set>/, clips/<set>/  unpacked pictures / clips; every file is checked against the md5 in its rows file before
                   the folder gets its <set>.ok mark (unpacked into <set>.partial first, renamed when complete)
  runs/<model>/    per-network work: photo/ (grams, scores), video/ (grams, scores), physion/, logs/, results_*.csv
Grams and scores already in runs/<model>/ are reused (each script skips what it has), so a second benchmark of the
same group, or a rerun after a failure, does only what is missing.

What the stored runs did, and this runner does the same way:
  photo   bl_photo_run_v9.py --groups <group> (BBScore's own model wrapper, preprocessing and hooks; float16 autocast,
          a layer redone in bfloat16 when a feature is not finite; TAU, dfm, dfm_lstm always bfloat16), batch 16
          (BL_BATCH; set $BBS_BATTERY_BATCH to change it; run.py's --batch-size is not used, so results match the
          stored ones). Kernel-group readout: main zoo --readout f64 (float64 Cholesky; on the GPU when it has
          >= 70 GB, else on the CPU, same numbers to float64 rounding), controlled zoo --readout f32h --f32h_tries 2;
          $BBS_BATTERY_READOUT / $BBS_BATTERY_REF_DEV override. Then the gram scorers (bl_score.py, bl_score2.py,
          bl_score_imx.py) and bl_collect_tasks3.py (the long table: model, layer, name, set, task, metric, value, n).
  video   bl_video_gram_v6.py (40 frames per clip), then bl_vscore.py / bl_vscore_isik.py (+ the collector), or for the
          action sets bl_score_v3.py (headline acc_test_refit per official split and their mean).
  physion phys_scale_v4.py on one Physion benchmark (BBScore's Physion data classes); headline gt_accuracy, method
          'ridge'.
  twins   twin_<base> (random start-up weights of a trained network) run through bl_twin_run.py with the banked
          weights the stored runs used: twins/twin_<base>.pt from the bucket into <battery folder>/twin_bank/ (md5
          checked), or $BBS_BATTERY_TWIN_BANK = a folder that already holds twin_<base>.pt.
  float32 s3d-HT100 and twin_s3d-HT100 run in full float32 (photo: bl_fp32_run_v2.py; video: --fp32).
Extra packages: sapiens*, openclip* and imagebind* networks need their packages on PYTHONPATH (as for any
BBScore run of them); the runner passes the caller's environment through. The four cwm* rows in
layers_main.csv need the lab's private ccwm package; that model is not in this public copy, so those rows
fail with "model not found".
THINGS needs the THINGS odd-one-out trial files (Hebart et al. 2023, OSF): things/triplets/{trainset,validationset,
testset3}.txt from the bucket into in/things/triplets/, or $BBS_THINGS_TRIPLETS = a folder that already holds them
(md5s checked below either way).
One GPU: the scripts expect exactly one visible card; the runner shows them the first one of CUDA_VISIBLE_DEVICES.
"""
import concurrent.futures
import contextlib
import csv
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

from . import sets as S

REPO = os.path.dirname(os.path.dirname(S.HERE))
PY = sys.executable
THINGS_TRIPLETS_MD5 = {'trainset.txt': 'f9a214d2cc631838c08f36e4e2ad66de',
                       'validationset.txt': '920638c5bbc905048ca583a6dcbdc016',
                       'testset3.txt': '7376ac531fabea2044beb096775c4b94'}


def code(name):
    return os.path.join(S.CODE, name)


def safe(s):
    return re.sub(r'[^A-Za-z0-9._-]', '_', s)


def data_home():
    d = os.environ.get('SCIKIT_LEARN_DATA')
    if not d:
        raise RuntimeError('SCIKIT_LEARN_DATA is not set (BBScore data home)')
    return d


def root():
    return os.environ.get('BBS_BATTERY_DATA') or os.path.join(data_home(), 'Battery')


def log(*a):
    print(f'[battery {time.strftime("%H:%M:%S")}]', *a, flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


@contextlib.contextmanager
def lock(name):
    d = os.path.join(root(), 'locks')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, safe(name) + '.lock'), 'w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------- data ----------------
def fetch(obj, dest):
    """Download one bucket object to dest (unless a checked copy is there) and check its byte size and md5."""
    size, md5 = S.OBJECTS[obj]
    mark = dest + '.checked'
    if os.path.exists(dest) and os.path.exists(mark) and os.path.getsize(dest) == size \
            and open(mark).read().strip() == md5:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not (os.path.exists(dest) and os.path.getsize(dest) == size):
        url = S.BUCKET_URL + urllib.parse.quote(obj)
        log(f'download {obj} ({size / 2**30:.2f} GB)')
        part = dest + '.part'
        with urllib.request.urlopen(url, timeout=120) as r, open(part, 'wb') as fh:
            shutil.copyfileobj(r, fh, 1 << 22)
        os.replace(part, dest)
    got = (os.path.getsize(dest), md5_file(dest))
    if got != (size, md5):
        raise RuntimeError(
            f'{dest}: {got[0]} bytes md5 {got[1]}, table {size} bytes md5 {md5}; not used')
    with open(mark, 'w') as fh:
        fh.write(md5 + '\n')
    return dest


def check_tar_md5_file(tar_md5_path, want):
    got = open(tar_md5_path).read().strip()[:32]
    if got != want:
        raise RuntimeError(f'{tar_md5_path} says {got}, the tar has {want}')


def write_checked_copy(src, dst, want_md5, fix=None):
    """rows/<set>_rows.csv: a copy of src (or fix(src, tmp)) whose md5 must be want_md5."""
    if os.path.exists(dst) and md5_file(dst) == want_md5:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.tmp'
    if fix is None:
        shutil.copyfile(src, tmp)
    else:
        fix(src, tmp)
    got = md5_file(tmp)
    if got != want_md5:
        raise RuntimeError(
            f'{dst}: md5 {got}, expected {want_md5} (left as {tmp})')
    os.replace(tmp, dst)
    return dst


def check_files(folder, rows_csv):
    """Every (path, md5) of the rows file must be a file under folder with that md5."""
    with open(rows_csv, newline='') as fh:
        todo = [(r['path'], r['md5']) for r in csv.DictReader(fh)]
    paths = sorted(set(todo))

    def one(pm):
        p = os.path.join(folder, pm[0])
        return pm if not os.path.isfile(p) or md5_file(p) != pm[1] else None

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        bad = [b for b in ex.map(one, paths) if b]
    if bad:
        raise RuntimeError(f'{folder}: {len(bad)} of {len(paths)} files missing or with another md5, '
                           f'e.g. {bad[:3]}')
    return len(paths)


def unpack(tar, folder, rows_csv):
    """Unpack a checked tar into folder (via folder.partial), check every file against the rows file, mark .ok."""
    if os.path.exists(folder + '.ok'):
        return
    part = folder + '.partial'
    for p in (folder, part):
        if os.path.exists(p):
            raise RuntimeError(
                f'{p} exists without {folder}.ok (an earlier unpack stopped); move it away and rerun')
    os.makedirs(part)
    log(f'unpack {os.path.basename(tar)} -> {folder}')
    subprocess.run(['tar', '-m', '-C', part, '-xf', tar], check=True)
    n = check_files(part, rows_csv)
    os.rename(part, folder)
    with open(folder + '.ok', 'w') as fh:
        fh.write(
            f'{n} files checked against {os.path.basename(rows_csv)} md5 {md5_file(rows_csv)}\n')
    log(f'{folder}: {n} files checked')


def ensure_photo(s):
    R = root()
    with lock('data_' + s):
        rows_obj, tar_obj = f'{s}/{s}_rows.csv', f'{s}/{s}_img.tar'
        src_rows = fetch(rows_obj, os.path.join(R, 'in', rows_obj))
        for ex in S.EXTRA_OBJECTS.get(s, []):
            fetch(ex, os.path.join(R, 'in', ex))
        out_rows = os.path.join(R, 'rows', f'{s}_rows.csv')
        # the stored runs' rows (43 placeholder rows dropped), kept in the bucket as its own file
        if s == 'lamem':
            fixed = fetch(S.LAMEM_FIXED_OBJECT, os.path.join(
                R, 'in', S.LAMEM_FIXED_OBJECT))
            write_checked_copy(fixed, out_rows, S.SCORING_ROWS_MD5['lamem'])
        else:
            write_checked_copy(src_rows, out_rows, S.OBJECTS[rows_obj][1])
        folder = os.path.join(R, 'img', s)
        if not os.path.exists(folder + '.ok'):
            tar = fetch(tar_obj, os.path.join(R, 'in', tar_obj))
            check_tar_md5_file(fetch(
                tar_obj + '.md5', os.path.join(R, 'in', tar_obj + '.md5')), S.OBJECTS[tar_obj][1])
            unpack(tar, folder, out_rows)


def build_ssv2():
    """in/ssv2/ssv2_rows.csv + ssv2_vid.tar rebuilt from SSV2_pruned by bl_build_vidcls.py (md5s in sets.SSV2_BUILT)."""
    R = root()
    out = os.path.join(R, 'in', 'ssv2')
    done = all(os.path.exists(os.path.join(out, f)) and os.path.exists(os.path.join(out, f + '.checked'))
               for f in S.SSV2_BUILT)
    if done:
        return out
    src = os.path.join(R, 'in', 'ssv2_src', 'ssv2_pruned')
    for obj in S.SSV2_SOURCE:
        fetch(obj, os.path.join(src, os.path.basename(obj)))
    with open(os.path.join(src, 'MD5SUMS'), 'w') as fh:
        for obj in S.SSV2_SOURCE:
            fh.write(f'{S.OBJECTS[obj][1]}  {os.path.basename(obj)}\n')
    work = os.path.join(R, 'build', 'ssv2')
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    cmd = [PY, '-u', code('bl_build_vidcls.py'), '--set', 'ssv2', '--data', os.path.dirname(src), '--work', work,
           '--out_dir', out, '--ncpu', str(min(16, os.cpu_count() or 1))]
    call(cmd, dict(os.environ), os.path.join(R, 'build', 'ssv2_build.log'))
    for f, (size, md5) in S.SSV2_BUILT.items():
        p = os.path.join(out, f)
        got = (os.path.getsize(p), md5_file(p))
        if got != (size, md5):
            raise RuntimeError(
                f'rebuilt {p}: {got}, the stored runs used {size} bytes md5 {md5}')
        with open(p + '.checked', 'w') as fh:
            fh.write(md5 + '\n')
    check_tar_md5_file(os.path.join(out, 'ssv2_vid.tar.md5'),
                       S.SSV2_BUILT['ssv2_vid.tar'][1])
    log(
        f'ssv2 rebuilt and matches the stored set; the builder work folder {work} is no longer needed')
    return out


def ensure_video(s):
    R = root()
    with lock('data_' + s):
        if s == 'ssv2':
            d = build_ssv2()
            src_rows, tar = os.path.join(
                d, 'ssv2_rows.csv'), os.path.join(d, 'ssv2_vid.tar')
        else:
            rows_obj, tar_obj = f'{s}/{s}_rows.csv', f'{s}/{s}_vid.tar'
            src_rows = fetch(rows_obj, os.path.join(R, 'in', rows_obj))
            tar = None
        out_rows = os.path.join(R, 'rows', f'{s}_rows.csv')
        if s in ('hmdb51', 'ucf101', 'diving48', 'ssv2'):
            want = S.SCORING_ROWS_MD5[s]
            if not (os.path.exists(out_rows) and md5_file(out_rows) == want):
                os.makedirs(os.path.dirname(out_rows), exist_ok=True)
                tmp = out_rows + '.tmp.csv'
                call([PY, '-u', code('bl_vcls_rows.py'), '--rows', src_rows, '--set', s, '--out', tmp],
                     dict(os.environ), os.path.join(R, 'rows', f'{s}_vcls.log'))
                write_checked_copy(tmp, out_rows, want)
        else:
            write_checked_copy(src_rows, out_rows,
                               S.OBJECTS[f'{s}/{s}_rows.csv'][1])
        folder = os.path.join(R, 'clips', s)
        if not os.path.exists(folder + '.ok'):
            if tar is None:
                tar = fetch(tar_obj, os.path.join(R, 'in', tar_obj))
                check_tar_md5_file(fetch(tar_obj + '.md5', os.path.join(R, 'in', tar_obj + '.md5')),
                                   S.OBJECTS[tar_obj][1])
            unpack(tar, folder, src_rows)


def things_triplets():
    """Folder with the THINGS odd-one-out trial files: $BBS_THINGS_TRIPLETS if set, else in/things/triplets/ filled
    from the bucket (things/triplets/*.txt). Every file's md5 must be the one the stored runs used."""
    d = os.environ.get('BBS_THINGS_TRIPLETS', '')
    if not d:
        d = os.path.join(root(), 'in', 'things', 'triplets')
        with lock('data_things_triplets'):
            for f in THINGS_TRIPLETS_MD5:
                fetch(f'things/triplets/{f}', os.path.join(d, f))
    for f, m in THINGS_TRIPLETS_MD5.items():
        got = md5_file(os.path.join(d, f))
        if got != m:
            raise RuntimeError(f'{d}/{f}: md5 {got}, the stored runs used {m}')
    return d


# ---------------- running the stored scripts ----------------
def call(cmd, env, logfile):
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    log('run', ' '.join(cmd), f'(log {logfile})')
    with open(logfile, 'a') as fh:
        fh.write(f'### {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(cmd)}\n')
        fh.flush()
        rc = subprocess.run(cmd, env=env, cwd=REPO, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = open(logfile, errors='replace').read()[-3000:]
        raise RuntimeError(
            f'exit {rc}: {" ".join(cmd)}\n--- end of {logfile} ---\n{tail}')


def base_env(run_dir):
    e = dict(os.environ)
    e['BBS_ROOT'] = REPO
    # the photo runner's network weight folder
    e.setdefault('VG_WEIGHTS', os.path.join(data_home(), 'weights'))
    os.makedirs(e['VG_WEIGHTS'], exist_ok=True)
    e['BL_BATCH'] = os.environ.get('BBS_BATTERY_BATCH', '16')
    cvd = e.get('CUDA_VISIBLE_DEVICES')
    e['CUDA_VISIBLE_DEVICES'] = cvd.split(',')[0] if cvd else '0'
    e.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    e.setdefault('TMPDIR', os.path.join(run_dir, 'tmp'))
    os.makedirs(e['TMPDIR'], exist_ok=True)
    return e


def twin_bank(model):
    """Folder holding <model>.pt (the banked start-up weights of a twin_* network, as the stored runs used them):
    $BBS_BATTERY_TWIN_BANK if set, else <battery folder>/twin_bank/ filled from the bucket (twins/<model>.pt, md5
    checked). bl_twin_run.py checks the file again when it loads it (meta base/identifier, md5)."""
    bank = os.environ.get('BBS_BATTERY_TWIN_BANK', '')
    if bank:
        if not os.path.isfile(os.path.join(bank, model + '.pt')):
            raise RuntimeError(
                f'{model}: $BBS_BATTERY_TWIN_BANK={bank} has no {model}.pt')
        return bank
    obj = f'twins/{model}.pt'
    if obj not in S.OBJECTS:
        raise RuntimeError(f'{model}: no banked start-up weights in the bucket ({obj}); set $BBS_BATTERY_TWIN_BANK to '
                           f'a folder that holds {model}.pt')
    bank = os.path.join(root(), 'twin_bank')
    with lock('data_' + model):
        fetch(obj, os.path.join(bank, model + '.pt'))
    return bank


def wrappers(model, env, run_dir, photo):
    w = []
    if model.startswith('twin_'):
        bank = twin_bank(model)
        env.update(BL_TWIN_BANK=bank, BL_TWIN_BANK_REQUIRE='1',
                   BL_TWIN_DIR=os.path.join(run_dir, 'twin_records'))
        os.makedirs(env['BL_TWIN_DIR'], exist_ok=True)
        w.append(code('bl_twin_run.py'))
    if photo and model in S.FP32_MODELS:
        env['BL_FP32_MODELS'] = model
        # after the twin runner (its import hook must come first)
        w.append(code('bl_fp32_run_v2.py'))
    return w


def readout_args(model):
    """Kernel-group readout as the stored runs: main zoo float64 (--readout f64), controlled zoo
    --readout f32h --f32h_tries 2 (float32 search + fit on the card, float64 fallback); --ref_dev = where the float64
    work runs (cuda when the card has >= 70 GB, else cpu; same numbers to float64 rounding)."""
    ro = os.environ.get('BBS_BATTERY_READOUT') or (
        'f32h' if S.is_controlled_zoo(model) else 'f64')
    dev = os.environ.get('BBS_BATTERY_REF_DEV')
    if not dev:
        import torch
        dev = 'cuda' if torch.cuda.is_available() and \
            torch.cuda.get_device_properties(0).total_memory >= 70 * 2**30 else 'cpu'
    return ['--readout', ro, '--ref_dev', dev] + (['--f32h_tries', '2'] if ro == 'f32h' else [])


def video_args(vset, model):
    """bl_video_gram_v6.py flags of the stored runs: --no_pin always; the action sets with a tiled Gram
    (--gram_tile 4096; SSv2 with the Gram on the CPU and one decoder thread); IntPhys 2, GRASP and Isik with the whole-block
    product (the default; their stored grams came from the v3 extractor, which v6 matches to ~1e-5)."""
    a = ['--no_pin']
    if vset == 'ssv2':
        a += ['--gram_tile', '4096', '--gram_dev', 'cpu', '--dec_threads', '1']
    elif vset in ('hmdb51', 'ucf101', 'diving48'):
        a += ['--gram_tile', '4096', '--gram_dev', 'cuda']
    if model in S.FP32_MODELS:
        a.append('--fp32')
    return a


def read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def collect(run_dir, env, logs):
    out = os.path.join(run_dir, 'collect.csv')
    call([PY, '-u', code('bl_collect_tasks3.py'), os.path.join(run_dir, 'photo'), out, os.path.join(run_dir, 'video')],
         env, logs)
    return read_csv(out)


def run(bench, model, layers):
    """Run benchmark `bench` (a key of sets.BENCHMARKS) on `model` at `layers`. Returns the long rows
    [dict(model, layer, name, set, task, metric, value, n), ...] of those layers, as the stored tables have them."""
    B = S.BENCHMARKS[bench]
    R = root()
    hint = dict(S.stored_layers(model))
    run_dir = os.path.join(R, 'runs', safe(model))
    logs = os.path.join(run_dir, 'logs', f'{bench}.log')
    os.makedirs(run_dir, exist_ok=True)
    kind = B['kind']
    if B['set'] == 'things':
        trip = things_triplets()  # before any long step
    for s in B['data']:
        (ensure_photo if s in S.PHOTO_SETS else ensure_video)(s)
    rows_dir, img = os.path.join(R, 'rows'), os.path.join(R, 'img')
    out = []
    with lock('run_' + model):
        env = base_env(run_dir)
        w = wrappers(model, env, run_dir, photo=kind in ('gram', 'kernel'))
        if kind in ('gram', 'kernel'):
            g = B['group']
            P = os.path.join(run_dir, 'photo')
            lay_csv = os.path.join(run_dir, f'layers_{safe(bench)}.csv')
            with open(lay_csv, 'w') as fh:
                for l in layers:
                    fh.write(f'{l},{hint.get(l, 0)},{model}__{l}\n')
            call([PY, '-u'] + w + [code('bl_photo_run_v9.py'), '--model', model, '--layers', lay_csv, '--groups', g,
                                   '--rows_dir', rows_dir, '--img_root', img, '--work',
                                   os.path.join(run_dir, 'photo_work'), '--out', P] + readout_args(model), env, logs)
            for l in layers:
                name = f'{model}__{l}'
                if kind == 'gram':
                    sd = os.path.join(P, 'scores', g)
                    if os.path.exists(os.path.join(sd, name + '.csv')):
                        continue
                    rows = os.path.join(rows_dir, f'{g}_rows.csv')
                    if B['scorer'] == 'bl_score':
                        cmd = [code('bl_score.py'), '--rows', rows, '--gram',
                               os.path.join(P, 'grams', g, name + '.npy'), '--out_dir', sd]
                    else:
                        gram = os.path.join(
                            P, 'grams', 'things_raw' if g == 'things' else g, name + '.npy')
                        cmd = [code('bl_score2.py'), '--mode', g, '--rows',
                               rows, '--grams', gram, '--out_dir', sd]
                        if g == 'cheng':
                            cmd += ['--items',
                                    os.path.join(R, 'in', 'cheng', 'cheng_items.csv')]
                        if g == 'things':
                            cmd += ['--triplets', trip]
                    call([PY, '-u'] + cmd, env, logs)
                elif g == 'k_imnet':
                    sd = os.path.join(P, 'scores', 'objectnet_mvh')
                    if not os.path.exists(os.path.join(sd, name + '.csv')):
                        call([PY, '-u', code('bl_score_imx.py'), '--extras',
                              os.path.join(P, 'scores', 'k_imnet',
                                           name + '.extra.npz'),
                              '--objectnet_rows', os.path.join(
                                  rows_dir, 'objectnet_rows.csv'),
                              '--mvh_rows', os.path.join(rows_dir,
                                                         'mvh_rows.csv'),
                              '--mvh_people', os.path.join(R, 'in', 'mvh', 'mvh_people.csv'), '--out_dir', sd],
                             env, logs)
            out = collect(run_dir, env, logs)
        elif kind in ('video', 'action'):
            v = B['vset']
            gd = os.path.join(run_dir, 'video', 'grams', v)
            sd = os.path.join(run_dir, 'video', 'scores', v)
            rows = os.path.join(rows_dir, f'{v}_rows.csv')
            todo = [l for l in layers if not os.path.exists(
                os.path.join(gd, safe(f'{model}__{l}') + '.npy'))]
            if todo:
                call([PY, '-u'] + w + [code('bl_video_gram_v6.py'), '--model', model, '--layers', ','.join(todo),
                                       '--rows', rows, '--vid_root', os.path.join(
                                           R, 'clips', v), '--out_dir', gd,
                                       '--feat_dir', os.path.join(run_dir, 'feat')] + video_args(v, model), env, logs)
            for l in layers:
                n = safe(f'{model}__{l}')
                if os.path.exists(os.path.join(sd, n + '.csv')):
                    continue
                gram = os.path.join(gd, n + '.npy')
                if kind == 'action':
                    cmd = [code('bl_score_v3.py'), '--rows', rows,
                           '--gram', gram, '--out_dir', sd]
                elif B['scorer'] == 'bl_vscore_isik':
                    cmd = [code('bl_vscore_isik.py'), '--rows',
                           rows, '--grams', gram, '--out_dir', sd]
                else:
                    cmd = [code('bl_vscore.py'), '--rows', rows,
                           '--gram', gram, '--out_dir', sd]
                call([PY, '-u'] + cmd, env, logs)
            if kind == 'video':
                out = collect(run_dir, env, logs)
            else:
                for l in layers:
                    n = safe(f'{model}__{l}')
                    t = read_csv(os.path.join(sd, n + '.csv'))
                    bad = [r for r in t if int(r['n_nonfinite']) != 0]
                    if bad:
                        raise RuntimeError(
                            f'{n}: {len(bad)} score lines with non-finite gram values')
                    for task in sorted({r['task'] for r in t}):
                        acc = {r['proto']: (float(r['acc_test_refit']), int(r['n_test'])) for r in t
                               if r['task'] == task}
                        assert sorted(acc) == sorted(
                            B['protos']), (n, task, sorted(acc))
                        for p in B['protos']:
                            out.append(dict(model=model, layer=l, name=n, set=v, task=f'{task}:{p}', metric='acc',
                                            value=acc[p][0], n=acc[p][1]))
                        out.append(dict(model=model, layer=l, name=n, set=v, task=f'{task}:mean', metric='acc',
                                        value=sum(
                                            acc[p][0] for p in B['protos']) / len(B['protos']),
                                        n=sum(acc[p][1] for p in B['protos'])))
        else:  # physion
            fam, kinds = B['family'], B['kinds']
            od = os.path.join(run_dir, 'physion', f'{kinds}_{fam}')
            env['SCIKIT_LEARN_DATA'] = data_home()
            env.setdefault('PYTORCH_CUDA_ALLOC_CONF',
                           'expandable_segments:True')
            call([PY, '-u'] + w + [code('phys_scale_v4.py'), '--model', model, '--layers', ','.join(layers),
                                   '--out_root', od, '--feat_dir', os.path.join(
                                       run_dir, 'feat'), '--families', fam,
                                   '--kinds', kinds, '--workers', str(min(16, os.cpu_count() or 1)), '--no_pin'],
                 env, logs)
            bname = f'OnlinePhysion{kinds}{fam}'
            for l in layers:
                n = safe(f'{model}__{l}')
                t = [r for r in read_csv(os.path.join(od, n, f'results_{fam}.csv'))
                     if r['benchmark'] == bname and r['method'] == 'ridge']
                if len(t) != 1:
                    raise RuntimeError(
                        f'{od}/{n}: {len(t)} ridge lines for {bname}')
                out.append(dict(model=model, layer=l, name=f'{model}__{l}', set=B['set'], task=bname,
                                metric='gt_accuracy', value=float(t[0]['gt_accuracy']), n=int(t[0].get('n_test') or 0)))
    want = set(layers)
    out = [r for r in out if r['model'] ==
           model and r['layer'] in want and r['set'] == B['set']]
    missing = want - {r['layer'] for r in out}
    if missing:
        raise RuntimeError(
            f'{bench} {model}: no scores for layers {sorted(missing)} (see {logs})')
    table = os.path.join(run_dir, f'results_{safe(bench)}.csv')
    with open(table + '.tmp', 'w', newline='') as fh:
        cw = csv.DictWriter(fh, fieldnames=[
                            'model', 'layer', 'name', 'set', 'task', 'metric', 'value', 'n'])
        cw.writeheader()
        cw.writerows(out)
    os.replace(table + '.tmp', table)
    return out, table
