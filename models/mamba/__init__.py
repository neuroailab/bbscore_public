from models import MODEL_REGISTRY
from .mamba import Mamba

MODEL_REGISTRY["mamba_130m"] = {
    "class": Mamba, "model_id_mapping": "MAMBA-130M"}
MODEL_REGISTRY["mamba_370m"] = {
    "class": Mamba, "model_id_mapping": "MAMBA-370M"}
MODEL_REGISTRY["mamba_790m"] = {
    "class": Mamba, "model_id_mapping": "MAMBA-790M"}
MODEL_REGISTRY["mamba_1_4b"] = {
    "class": Mamba, "model_id_mapping": "MAMBA-1.4B"}
MODEL_REGISTRY["mamba_2_8b"] = {
    "class": Mamba, "model_id_mapping": "MAMBA-2.8B"}
