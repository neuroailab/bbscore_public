"""ImageNet photos for the class readout that ObjectNet and
model-vs-human are scored with.

Russakovsky et al. (2015), ImageNet Large Scale Visual Recognition
Challenge, IJCV. 50 photos per class from the training set: 45 to fit
the readout and 5 to pick lam. (The folder also holds 50,000 more
photos that these benchmarks do not use.)
"""
from data.behavioral import SplitPhotoDataset


class ImageNetReadoutStimulusSet(SplitPhotoDataset):
    NAME = 'ImageNetReadout'
    FOLDER = 'imnet'
