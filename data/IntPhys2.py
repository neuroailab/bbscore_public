"""IntPhys 2: possible and impossible videos of everyday physics.

Bordes et al. (2025), IntPhys 2: Benchmarking intuitive physics
understanding in complex synthetic environments, arXiv:2506.09849.
The 1,012 videos of the main split: matched possible and impossible
versions of a scene, in four conditions (permanence, immutability,
continuity, solidity).
"""
from data.behavioral import PossibleImpossibleDataset


class IntPhys2StimulusSet(PossibleImpossibleDataset):
    NAME = 'IntPhys2'
    FOLDER = 'intphys2_main'
