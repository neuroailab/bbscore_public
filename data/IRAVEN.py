"""I-RAVEN: pick the answer that completes a 3 x 3 puzzle.

Hu et al. (2021), Stratified rule-aware network for abstract visual
reasoning, AAAI (arXiv:2002.06838). Each of the 8 answer options of a
puzzle is one picture (the puzzle with that option filled in); the label
is 1 for the right option. The 'item' column names the puzzle as
<layout>/<number>; the 7 layouts are also scored one at a time.
"""
from data.behavioral import SplitPhotoDataset


class IRAVENStimulusTrainSet(SplitPhotoDataset):
    NAME = 'IRAVEN'
    FOLDER = 'iraven'


class IRAVENStimulusTestSet(IRAVENStimulusTrainSet):
    SPLITS = ('test',)
