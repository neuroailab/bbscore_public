from models import MODEL_REGISTRY
from .qwen2vl import Qwen2VL

MODEL_REGISTRY["qwen2vl_2b"] = {
    "class": Qwen2VL, "model_id_mapping": "QWEN2-VL-2B"}
MODEL_REGISTRY["qwen2vl_7b"] = {
    "class": Qwen2VL, "model_id_mapping": "QWEN2-VL-7B"}
