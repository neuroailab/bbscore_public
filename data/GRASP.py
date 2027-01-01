"""GRASP level 2: possible and impossible videos of intuitive physics.

Jassim et al. (2024), GRASP: A novel benchmark for evaluating language
GRounding And Situated Physics understanding in multimodal language
models, IJCAI 2024 (arXiv:2311.09048). The 4,096 videos of level 2:
matched possible and impossible versions of a scene, 256 in each of 16
conditions (collision, continuity, gravity, ...).
"""
from data.behavioral import PossibleImpossibleDataset


class GRASPStimulusSet(PossibleImpossibleDataset):
    NAME = 'GRASP'
    FOLDER = 'grasp_l2'
