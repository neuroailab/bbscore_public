"""FMD: the Flickr Material Database, 10 materials.

Sharan, Rosenholtz & Adelson (2014), Accuracy and speed of material
categorization in real-world images, Journal of Vision. 1,000 photos,
scored on 5 rounds that each hold out 200 photos for testing.
"""
import numpy as np

from data.behavioral import BehavioralDataset

ROUNDS = ('split1', 'split2', 'split3', 'split4', 'split5')


class FMDStimulusSet(BehavioralDataset):
    NAME = 'FMD'
    FOLDER = 'fmd'

    def test_sets(self) -> list:
        """The test positions of each round."""
        return [np.flatnonzero(self.rows[r] == 'test') for r in ROUNDS]
