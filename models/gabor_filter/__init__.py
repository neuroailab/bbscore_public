from models import MODEL_REGISTRY
from .gabor_filter import GaborFilter
from .seeded_gabor import SeededGabor

MODEL_REGISTRY["gabor_filter"] = {
    "class": GaborFilter,
    "model_id_mapping": "gabor_filter"
}

MODEL_REGISTRY["gabor_filter_small"] = {
    "class": GaborFilter,
    "model_id_mapping": "gabor_filter_small"
}

MODEL_REGISTRY["gabor_filter_tiny"] = {
    "class": GaborFilter,
    "model_id_mapping": "gabor_filter_tiny"
}

MODEL_REGISTRY["gabor_filter_stochastic"] = {
    "class": GaborFilter,
    "model_id_mapping": "gabor_filter_stochastic"
}

MODEL_REGISTRY["gabor_filter_tiny_cmatch"] = {
    "class": SeededGabor,
    "model_id_mapping": "gabor_filter_tiny_cmatch"
}

MODEL_REGISTRY["gabor_filter_tiny_cmatch_fullwin"] = {
    "class": SeededGabor,
    "model_id_mapping": "gabor_filter_tiny_cmatch_fullwin"
}
