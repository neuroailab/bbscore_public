from models import MODEL_REGISTRY
from .imagebind import ImageBind

MODEL_REGISTRY["imagebind_huge"] = {
    "class": ImageBind, "model_id_mapping": "IMAGEBIND-HUGE"}
