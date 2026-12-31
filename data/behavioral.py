"""Shared code of the behavioral benchmarks' stimulus sets.

The files come from the public bucket gs://bbscore_datasets, read over
https, so no Google account is needed. Every download is checked against
the size and md5 listed in behavioral_objects.csv. A file that does not
match raises an error and is never used. An archive is unpacked into
<folder>.partial; every file in it is checked against the md5 column of
the set's rows file, and only then is the folder renamed and marked with
<folder>.ok. Later runs find the marks and skip all of this.

Videos are read with decord, 40 frames per clip at
round(linspace(0, n - 1, 40)), as in the stored scores.
"""
import concurrent.futures
import contextlib
import functools
import hashlib
import math
import os
import tarfile
import urllib.parse
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import get_data_home

from data.base import BaseDataset

BUCKET_URL = 'https://storage.googleapis.com/bbscore_datasets/'
OBJECTS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'behavioral_objects.csv')
N_FRAMES = 40
SEED = 42
VAL_SHARE = 0.1


def md5_file(path: str, chunk_size: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk_size), b''):
            h.update(block)
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def bucket_objects() -> Dict[str, tuple]:
    """{bucket object: (bytes, md5)} for every file these benchmarks use."""
    table = pd.read_csv(OBJECTS_CSV, dtype=str)
    return {obj: (int(size), md5) for obj, size, md5
            in zip(table['object'], table['bytes'], table['md5'])}


@contextlib.contextmanager
def file_lock(path: str):
    """Exclusive lock, so two jobs never unpack into one folder at once.

    Without fcntl (Windows) there is no lock.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_rows(path: str) -> pd.DataFrame:
    """A rows file with every column as text (empty cells stay '')."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_files(folder: str, paths: Sequence[str],
                md5s: Sequence[str]) -> int:
    """Every path must be a file under folder with its md5."""
    todo = sorted(set(zip(paths, md5s)))

    def wrong(item):
        path = os.path.join(folder, item[0])
        return not os.path.isfile(path) or md5_file(path) != item[1]

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        bad = [item for item, w in zip(todo, pool.map(wrong, todo)) if w]
    if bad:
        raise RuntimeError(f'{folder}: {len(bad)} of {len(todo)} files are '
                           f'missing or have another md5, e.g. {bad[:3]}.')
    return len(todo)


def extract_tar(tar_path: str, folder: str):
    """Unpack a tar, refusing absolute paths, '..' and links."""
    with tarfile.open(tar_path) as tar:
        if hasattr(tarfile, 'data_filter'):
            tar.extractall(folder, filter='data')
            return
        members = tar.getmembers()
        for m in members:
            parts = m.name.split('/')
            if (m.name.startswith('/') or '..' in parts
                    or not (m.isfile() or m.isdir())):
                raise RuntimeError(f'{tar_path}: unsafe member {m.name!r}.')
        tar.extractall(folder, members=members)


@contextlib.contextmanager
def checked_folder(folder: str):
    """Fill <folder>.partial, then rename it to folder and mark it .ok.

    Yields the .partial path. Stops if a folder from an earlier, broken
    run is in the way, so nothing half-written is ever used.
    """
    part = folder + '.partial'
    for path in (folder, part):
        if os.path.exists(path):
            raise RuntimeError(f'{path} exists without {folder}.ok (an '
                               f'earlier unpack stopped). Move it away and '
                               f'run again.')
    os.makedirs(part)
    yield part
    os.rename(part, folder)


def read_photo(path: str) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return image.convert('RGB')


def read_frames(path: str, n_frames: int = N_FRAMES) -> list:
    """n_frames RGB frames at round(linspace(0, n - 1, n_frames)).

    decord with one thread: threaded decoding fails on some VP9 clips
    (SSv2), and the frames are the same either way.
    """
    import decord  # needed only for the video sets
    reader = decord.VideoReader(path, ctx=decord.cpu(0), num_threads=1)
    idx = np.round(np.linspace(0, len(reader) - 1, n_frames)).astype(int)
    batch = reader.get_batch(idx.tolist())
    frames = batch.asnumpy() if hasattr(batch, 'asnumpy') else batch.numpy()
    return [Image.fromarray(frame) for frame in frames]


def action_splits(rows: pd.DataFrame, protocol: str) -> np.ndarray:
    """train / val / test / none of each clip under one official split.

    The action sets ship no validation clips, so a tenth of the training
    clips is held out. Clips cut from one source video (column 'group')
    stay together: the training groups, sorted by name, are shuffled with
    seed 42 and moved to validation in that order until the validation
    clips reach ceil(10% of the training clips).
    """
    split = rows[protocol].to_numpy()
    train = split == 'train'
    groups = np.array(sorted(set(rows['group'].to_numpy()[train])))
    order = groups[np.random.RandomState(SEED).permutation(len(groups))]
    size = rows[train].groupby('group').size()
    goal = math.ceil(VAL_SHARE * train.sum())
    val, n = set(), 0
    for group in order:
        if n >= goal:
            break
        val.add(group)
        n += int(size[group])
    return np.where(train & rows['group'].isin(val).to_numpy(), 'val', split)


def split_md5(paths: Sequence[str], split: Sequence[str]) -> str:
    """md5 of 'path,split' lines, to check a split against the stored one."""
    text = '\n'.join(f'{p},{s}' for p, s in zip(paths, split))
    return hashlib.md5(text.encode()).hexdigest()


class BehavioralDataset(BaseDataset):
    """Base class of the behavioral benchmarks' stimulus sets.

    A subclass sets
      NAME: its data folder, get_data_home()/<NAME>, shared by the set's
        Train and Test classes;
      FOLDER: its folder in the bucket. The rows file is
        <FOLDER>/<FOLDER>_rows.csv (or ROWS) and the photos or clips are
        in <FOLDER>/<FOLDER>_img.tar or <FOLDER>/<FOLDER>_vid.tar;
      VIDEO: True for clips, False for photos;
      EXTRA: other files of the bucket folder the benchmark reads;
      LABEL, LABEL_TYPE: the column returned as the label, and its type;
    and may override keep(rows) to serve only some rows (for example the
    test rows), make_labels(rows) for labels that are not one column, and
    prepare() and media_path(path) for files laid out another way.

    Items are (preprocess(stimulus), label). The stimulus is one RGB
    photo, or a list of N_FRAMES RGB frames.
    """

    NAME = ''
    FOLDER = ''
    ROWS: Optional[str] = None
    VIDEO = False
    EXTRA: Sequence[str] = ()
    LABEL = 'label'
    LABEL_TYPE: Callable = int

    def __init__(self, root_dir: Optional[str] = None,
                 preprocess: Optional[Callable] = None):
        if root_dir is None:
            root_dir = os.path.join(get_data_home(), self.NAME)
        super().__init__(root_dir)
        self.preprocess = preprocess
        self.media_dir = os.path.join(
            self.root_dir, 'videos' if self.VIDEO else 'images')
        with file_lock(os.path.join(self.root_dir, 'download.lock')):
            all_rows = self.prepare()
        keep = np.asarray(self.keep(all_rows), dtype=bool)
        self.rows = all_rows[keep].reset_index(drop=True)
        self.labels = self.make_labels(self.rows)
        self.paths = [self.media_path(p) for p in self.rows['path']]

    def keep(self, rows: pd.DataFrame) -> np.ndarray:
        """Which rows this stimulus set serves (all by default)."""
        return np.ones(len(rows), dtype=bool)

    def make_labels(self, rows: pd.DataFrame) -> np.ndarray:
        """One label per row: the LABEL column as LABEL_TYPE."""
        return rows[self.LABEL].map(self.LABEL_TYPE).to_numpy()

    def media_path(self, path: str) -> str:
        """Local file of a row's 'path'."""
        return os.path.join(self.media_dir, path)

    def path(self, name: str) -> str:
        """Local copy of a file of the set's bucket folder."""
        return os.path.join(self.root_dir, name)

    def fetch_checked(self, name: str, folder: Optional[str] = None) -> str:
        """Download one file of the bucket folder and check size and md5.

        A copy that was checked before (it has a .checked mark) is reused.
        """
        obj = f'{folder or self.FOLDER}/{name}'
        size, md5 = bucket_objects()[obj]
        dest = self.path(name)
        mark = dest + '.checked'
        if os.path.isfile(dest) and os.path.getsize(dest) == size:
            if os.path.isfile(mark):
                with open(mark) as f:
                    if f.read().strip() == md5:
                        return dest
            if md5_file(dest) == md5:
                with open(mark, 'w') as f:
                    f.write(md5 + '\n')
                return dest
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + '.part'
        self._fetch_http(BUCKET_URL + urllib.parse.quote(obj), part)
        got = (os.path.getsize(part), md5_file(part))
        if got != (size, md5):
            raise RuntimeError(f'{obj}: downloaded {got[0]} bytes with md5 '
                               f'{got[1]}, expected {size} bytes with md5 '
                               f'{md5}. The file is not used (kept as '
                               f'{part}).')
        os.replace(part, dest)
        with open(mark, 'w') as f:
            f.write(md5 + '\n')
        return dest

    def prepare(self) -> pd.DataFrame:
        """Download and check the set's files. Returns all its rows."""
        rows_path = self.fetch_checked(self.ROWS
                                       or f'{self.FOLDER}_rows.csv')
        for name in self.EXTRA:
            self.fetch_checked(name)
        rows = read_rows(rows_path)
        if not os.path.exists(self.media_dir + '.ok'):
            kind = 'vid' if self.VIDEO else 'img'
            tar = self.fetch_checked(f'{self.FOLDER}_{kind}.tar')
            with checked_folder(self.media_dir) as part:
                print(f'Unpacking {tar} ...')
                extract_tar(tar, part)
                n = check_files(part, rows['path'], rows['md5'])
            with open(self.media_dir + '.ok', 'w') as f:
                f.write(f'{n} files checked against '
                        f'{os.path.basename(rows_path)} md5 '
                        f'{md5_file(rows_path)}\n')
        return rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path = self.paths[idx]
        stimulus = read_frames(path) if self.VIDEO else read_photo(path)
        if self.preprocess is not None:
            stimulus = self.preprocess(stimulus)
        return stimulus, self.labels[idx]


class PossibleImpossibleDataset(BehavioralDataset):
    """Possible and impossible videos of one scene (IntPhys 2, GRASP).

    The label is 1 for an impossible video and 0 for a possible one. The
    rows also give each video's scene, condition and pair, which the
    metric needs (see dual_ridge_pair_accuracy).
    """

    VIDEO = True

    def make_labels(self, rows: pd.DataFrame) -> np.ndarray:
        return 1 - rows['possible'].astype(int).to_numpy()


class ActionDataset(BehavioralDataset):
    """Action clips scored on the set's official train / test splits.

    Every clip is served once, in rows order. self.splits holds, for each
    protocol in PROTOCOLS, 'train', 'val', 'test' or 'none' per clip (see
    action_splits). Each split is checked against SPLIT_MD5, the split
    the stored scores used.
    """

    VIDEO = True
    PROTOCOLS: Sequence[str] = ('split1',)
    SPLIT_MD5: Dict[str, str] = {}

    def __init__(self, root_dir: Optional[str] = None,
                 preprocess: Optional[Callable] = None):
        super().__init__(root_dir, preprocess)
        self.splits = {}
        for protocol in self.PROTOCOLS:
            split = action_splits(self.rows, protocol)
            got = split_md5(self.rows['path'], split)
            if got != self.SPLIT_MD5[protocol]:
                raise RuntimeError(f'{self.NAME} {protocol}: split md5 {got}, '
                                   f'expected {self.SPLIT_MD5[protocol]}.')
            self.splits[protocol] = split


class SplitPhotoDataset(BehavioralDataset):
    """Photos with a fixed train / validation / test split.

    SPLIT_COLUMN names the rows' split column. The Train class serves the
    rows whose split is in SPLITS (train and validation); the Test class
    sets SPLITS = ('test',). val_index() gives the validation positions
    the metric picks lam on.
    """

    SPLIT_COLUMN = 'split_50k'
    SPLITS: Sequence[str] = ('train', 'val')

    def keep(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[self.SPLIT_COLUMN].isin(self.SPLITS).to_numpy()

    def val_index(self) -> np.ndarray:
        return np.flatnonzero(self.rows[self.SPLIT_COLUMN] == 'val')
