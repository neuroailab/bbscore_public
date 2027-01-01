"""HMDB51: 51 human actions in movie and web clips.

Kuehne et al. (2011), HMDB: A large video database for human motion
recognition, ICCV. Scored on the three official train / test splits.
"""
from data.behavioral import ActionDataset


class HMDB51StimulusSet(ActionDataset):
    NAME = 'HMDB51'
    FOLDER = 'hmdb51'
    PROTOCOLS = ('split1', 'split2', 'split3')
    SPLIT_MD5 = {'split1': '23e3b4dacee1e8eb6ea3dbe24e5fdfee',
                 'split2': '97b263101afbede542317ff154245aa3',
                 'split3': 'a44a1eef112e777bf1aea00ff222a16e'}
