"""Registers the 447 controlled-zoo networks (305 EPFL scaling zoo + 142 vision transformers); see loaders.py.
Names: gokce__<model_id>__final and vz__<model_id>. The layers scored on the behavioral benchmarks are in LAYERS[name]
(four per network), e.g. python run.py --model <name> --layer <layer> ...
"""
from models import MODEL_REGISTRY
from .loaders import LAYERS, MODELS, ControlledZooModel

for _name in MODELS:
    MODEL_REGISTRY[_name] = {
        "class": ControlledZooModel, "model_id_mapping": _name}
