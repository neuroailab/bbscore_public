"""Diving48: dives that differ only in the order of their movements.

Li, Li & Vasconcelos (2018), RESOUND: Towards action recognition without
representation bias, ECCV. The classes share scenes and objects, so a
single frame says little. Scored on the official train / test split;
47 of the 48 classes have clips in this copy.
"""
from data.behavioral import ActionDataset


class Diving48StimulusSet(ActionDataset):
    NAME = 'Diving48'
    FOLDER = 'diving48'
    SPLIT_MD5 = {'split1': 'af0bbb5f1b45d1b0be7732a091cd078d'}
