from models import MODEL_REGISTRY
from .roberta import RoBERTa

MODEL_REGISTRY["roberta_large"] = {
    "class": RoBERTa, "model_id_mapping": "RoBERTa-Large"}
