"""CIFAR-10H: the 10,000 CIFAR-10 test photos labelled by people.

Peterson et al. (2019), Human uncertainty makes classification more
robust, ICCV. The readout is fitted on 800 CIFAR-10 training photos,
lam is picked on 200 more, and it is scored on the 10,000 test photos.
"""
from data.behavioral import SplitPhotoDataset


class CIFAR10HStimulusTrainSet(SplitPhotoDataset):
    NAME = 'CIFAR10H'
    FOLDER = 'cifar10h'
    SPLIT_COLUMN = 'split_1k'


class CIFAR10HStimulusTestSet(CIFAR10HStimulusTrainSet):
    SPLITS = ('test',)
