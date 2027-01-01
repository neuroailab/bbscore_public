"""LaMem: how memorable each photo is, from a memory game.

Khosla et al. (2015), Understanding and predicting image memorability
at a large scale, ICCV. The label is the photo's memorability score.
"""
from data.behavioral import SplitPhotoDataset


class LaMemStimulusTrainSet(SplitPhotoDataset):
    NAME = 'LaMem'
    FOLDER = 'lamem'
    ROWS = 'lamem_rows_fixed.csv'
    LABEL_TYPE = float


class LaMemStimulusTestSet(LaMemStimulusTrainSet):
    SPLITS = ('test',)
