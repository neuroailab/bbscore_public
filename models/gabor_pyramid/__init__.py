from models import MODEL_REGISTRY
from .gabor_pyramid import GaborPyramid
from .dog_pyramid import DoGPyramidModel

MODEL_REGISTRY["gabor_pyramid"] = {
    "class": GaborPyramid,
    "model_id_mapping": "gabor_pyramid"
}

MODEL_REGISTRY["gabor_pyramid_orisum"] = {
    "class": GaborPyramid,
    "model_id_mapping": "gabor_pyramid_orisum"
}

MODEL_REGISTRY["dog_pyramid"] = {
    "class": DoGPyramidModel,
    "model_id_mapping": "dog_pyramid"
}
