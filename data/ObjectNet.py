"""ObjectNet: objects photographed at odd angles, places and backgrounds.

Barbu et al. (2019), ObjectNet: A large-scale bias-controlled dataset
for pushing the limits of object recognition models, NeurIPS. The
18,574 photos of the 113 classes that map to ImageNet classes; the
column imnet_idx lists each photo's ImageNet classes ('409|530').
"""
from data.behavioral import BehavioralDataset


class ObjectNetStimulusSet(BehavioralDataset):
    NAME = 'ObjectNet'
    FOLDER = 'objectnet'
