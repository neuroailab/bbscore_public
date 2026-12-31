from models import MODEL_REGISTRY
from .mert import MERT

MODEL_REGISTRY["mert_v1_95m"] = {
    "class": MERT, "model_id_mapping": "MERT-V1-95M"}
MODEL_REGISTRY["mert_v1_330m"] = {
    "class": MERT, "model_id_mapping": "MERT-V1-330M"}
