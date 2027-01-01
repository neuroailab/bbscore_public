"""FGVC-Aircraft: 100 aircraft variants.

Maji et al. (2013), Fine-grained visual classification of aircraft,
arXiv:1306.5151. The official split: 3,334 training, 3,333 validation
and 3,333 test photos.
"""
from data.behavioral import SplitPhotoDataset


class FGVCAircraftStimulusTrainSet(SplitPhotoDataset):
    NAME = 'FGVCAircraft'
    FOLDER = 'aircraft'


class FGVCAircraftStimulusTestSet(FGVCAircraftStimulusTrainSet):
    SPLITS = ('test',)
