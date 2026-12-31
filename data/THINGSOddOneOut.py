"""THINGS odd-one-out: people's choices on triplets of 1,854 objects.

Objects: Hebart et al. (2019), THINGS: A database of 1,854 object
concepts and more than 26,000 naturalistic object images, PLoS ONE.
Triplets: Hebart et al. (2023), THINGS-data, eLife. One reference photo
per object; the label is the object's index in the triplet files.
"""
import numpy as np
import pandas as pd

from data.behavioral import BehavioralDataset

TRIPLETS = ('triplets/trainset.txt', 'triplets/validationset.txt',
            'triplets/testset3.txt')


class THINGSOddOneOutStimulusSet(BehavioralDataset):
    NAME = 'THINGSOddOneOut'
    FOLDER = 'things'
    EXTRA = TRIPLETS
    LABEL = 'thing_idx'

    def triplets(self, name: str) -> np.ndarray:
        """(i, j, odd one) object indices of one triplet file."""
        return pd.read_csv(self.path(name), sep=r'\s+', header=None,
                           dtype=np.int64).to_numpy()
