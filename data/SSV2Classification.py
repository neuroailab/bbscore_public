"""Something-Something v2: 40 classes of hand-object actions.

Goyal et al. (2017), The "something something" video database for
learning and evaluating visual common sense, ICCV. The 40 classes and
the clips of SSV2Pruned (data/SSV2_pruned.py), scored on its train /
test split with a ridge readout.

The files are SSV2Pruned's: the same data folder, archives and unpacked
videos, so a set already downloaded for SSV2Pruned is reused. Here every
file is checked first: the archives against their md5, and each
unpacked video against the CRC-32 its archive lists.
"""
import concurrent.futures
import os
import zipfile
import zlib

import pandas as pd

from data.behavioral import ActionDataset, read_rows
from data.SSV2_pruned import SSV2Pruned

SPLITS = ('train', 'test')


def crc32_file(path: str, chunk_size: int = 1 << 22) -> int:
    crc = 0
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk_size), b''):
            crc = zlib.crc32(block, crc)
    return crc


def unzip_checked(zip_path: str, folder: str) -> int:
    """Unpack zip_path into folder, unless folder is there already.

    This is where SSV2Pruned unpacks it too (the archive's name without
    .zip). Absolute paths and '..' are refused. The archive is unpacked
    into folder.partial, then renamed. Either way, every file is then
    checked against the CRC-32 and size the archive lists.
    """
    with zipfile.ZipFile(zip_path) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        for info in infos:
            parts = info.filename.split('/')
            if info.filename.startswith('/') or '..' in parts:
                raise RuntimeError(f'{zip_path}: unsafe member '
                                   f'{info.filename!r}.')
        if not os.path.isdir(folder):
            part = folder + '.partial'
            if os.path.exists(part):
                raise RuntimeError(f'{part} exists (an earlier unpack '
                                   f'stopped). Move it away and run again.')
            print(f'Unpacking {zip_path} ...')
            archive.extractall(part, members=infos)
            os.rename(part, folder)

    def wrong(info):
        path = os.path.join(folder, info.filename)
        return (not os.path.isfile(path)
                or os.path.getsize(path) != info.file_size
                or crc32_file(path) != info.CRC)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        bad = [i.filename for i, w in zip(infos, pool.map(wrong, infos))
               if w]
    if bad:
        raise RuntimeError(f'{folder}: {len(bad)} of {len(infos)} videos '
                           f'are missing or differ from {zip_path}, e.g. '
                           f'{bad[:3]}.')
    return len(infos)


class SSV2ClassificationStimulusSet(ActionDataset):
    NAME = 'SSV2Pruned'
    FOLDER = 'SSV2_pruned'
    SPLIT_MD5 = {'split1': '808061f970a8972b8846efa6edf34892'}

    def prepare(self) -> pd.DataFrame:
        """Rows from the class maps: path '<split>/<file>', dense label."""
        classes = SSV2Pruned.ORIGINAL_CLASSES
        tables = []
        for split in SPLITS:
            table = read_rows(self.fetch_checked(f'{split}_classes_map.csv'))
            tables.append(pd.DataFrame({
                'path': [f'{split}/{f}' for f in table['filename']],
                'label': [str(classes.index(int(k)))
                          for k in table['class']],
                'class': table['class'],
                'split1': split}))
        rows = pd.concat(tables, ignore_index=True)
        rows['group'] = rows['path']
        rows['dense'] = rows['label'].astype(int)
        rows = rows.sort_values(['dense', 'path'], kind='mergesort')
        rows = rows.drop(columns='dense').reset_index(drop=True)

        mark = os.path.join(self.media_dir, 'videos.ok')
        if not os.path.exists(mark):
            os.makedirs(self.media_dir, exist_ok=True)
            n = sum(unzip_checked(
                self.fetch_checked(f'ssv2_{split}_videos.zip'),
                os.path.join(self.media_dir, f'ssv2_{split}_videos'))
                for split in SPLITS)
            with open(mark, 'w') as f:
                f.write(f'{n} videos checked against the archives\n')
        return rows

    def media_path(self, path: str) -> str:
        split, name = path.split('/', 1)
        return os.path.join(self.media_dir, f'ssv2_{split}_videos', name)
