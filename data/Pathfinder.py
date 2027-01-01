"""Pathfinder: are two dots joined by one curved path? Path length 14.

Linsley et al. (2018), Learning long-range spatial dependencies with
horizontal gated recurrent units, NeurIPS (arXiv:1805.08315). 45,000
training, 5,000 validation and 10,000 test pictures.
"""
from data.behavioral import SplitPhotoDataset


class Pathfinder14StimulusTrainSet(SplitPhotoDataset):
    NAME = 'Pathfinder14'
    FOLDER = 'pf14'


class Pathfinder14StimulusTestSet(Pathfinder14StimulusTrainSet):
    SPLITS = ('test',)
