"""SVRT: 23 same-different and spatial-relation problems.

Fleuret et al. (2011), Comparing machines and humans on a visual
categorization test, PNAS. Per problem 1,800 training, 200 validation
and 2,000 test pictures. The problems are fitted and scored one at a
time and never pooled.
"""
from data.behavioral import SplitPhotoDataset


class SVRTStimulusTrainSet(SplitPhotoDataset):
    NAME = 'SVRT'
    FOLDER = 'svrt'


class SVRTStimulusTestSet(SVRTStimulusTrainSet):
    SPLITS = ('test',)
