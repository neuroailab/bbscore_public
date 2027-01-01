"""Two-person action videos rated by people on 12 social features.

McMahon, Bonner & Isik (2023), Hierarchical organization of social action
features along the lateral visual pathway, Current Biology. 250 videos
(200 train, 50 test); each comes with the mean rating of every feature
in RATINGS, the label of the item.
"""
import numpy as np
import pandas as pd

from data.behavioral import BehavioralDataset

RATINGS = ['indoor', 'expanse', 'transitivity', 'agent_distance',
           'facingness', 'joint_action', 'communication', 'cooperation',
           'dominance', 'intimacy', 'valence', 'arousal']


class McMahon2023SocialActionsStimulusTrainSet(BehavioralDataset):
    NAME = 'McMahon2023SocialActions'
    FOLDER = 'isik'
    VIDEO = True
    SPLIT = 'train'

    def keep(self, rows: pd.DataFrame) -> np.ndarray:
        return (rows['split'] == self.SPLIT).to_numpy()

    def make_labels(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[RATINGS].astype(float).to_numpy()


class McMahon2023SocialActionsStimulusTestSet(
        McMahon2023SocialActionsStimulusTrainSet):
    SPLIT = 'test'
