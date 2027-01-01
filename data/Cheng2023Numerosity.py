"""Which of two dot pictures has more dots, with people's error rates.

Cheng et al. (2023), Scientific Data,
https://www.nature.com/articles/s41597-023-01933-6. Five datasets
(ds1 ... ds5) of comparison trials, each with the share of people who
got it wrong. The trials are listed in cheng_items.csv; the label of
each picture is its number of dots.
"""
import numpy as np

from data.behavioral import BehavioralDataset, read_rows

ITEMS = 'cheng_items.csv'


class Cheng2023NumerosityStimulusSet(BehavioralDataset):
    NAME = 'Cheng2023Numerosity'
    FOLDER = 'cheng'
    EXTRA = (ITEMS,)
    LABEL_TYPE = float

    def items(self) -> dict:
        """One entry per trial, as NumerosityComparison reads them.

        picture1 and picture2 are rows of this set; picture2 is -1 for
        trials that show one picture.
        """
        table = read_rows(self.path(ITEMS))
        return {'dataset': table['subset'].tolist(),
                'picture1': table['pic1_row'].astype(int).tolist(),
                'picture2': table['pic2_row'].astype(int).tolist(),
                'more': table['more'].astype(int).tolist(),
                'fold': table['fold'].astype(int).tolist(),
                'error_rate': table['err_rate'].astype(float).tolist()}

    def count_pictures(self) -> np.ndarray:
        """The 31 pictures ds3 shows; its readout learns their counts."""
        return np.flatnonzero((self.rows['task'] == 'cheng_ds3')
                              & (self.rows['role'] == 'shown'))
