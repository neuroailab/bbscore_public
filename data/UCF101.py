"""UCF101: 101 human actions in web clips.

Soomro, Zamir & Shah (2012), UCF101: A dataset of 101 human actions
classes from videos in the wild, arXiv:1212.0402. Scored on the three
official train / test splits.
"""
from data.behavioral import ActionDataset


class UCF101StimulusSet(ActionDataset):
    NAME = 'UCF101'
    FOLDER = 'ucf101'
    PROTOCOLS = ('split1', 'split2', 'split3')
    SPLIT_MD5 = {'split1': '83886305b7747b24d04c8066a4ff60d3',
                 'split2': '8818cdb1c6c55f28100bb6b66dabd08a',
                 'split3': '0b01db6338edddf6913947eff837b14b'}
