from models import MODEL_REGISTRY
from .sapiens import Sapiens

# Sapiens v1 — TorchScript backbones (4 sizes).
MODEL_REGISTRY["sapiens_v1_03b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V1-0.3B"}
MODEL_REGISTRY["sapiens_v1_06b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V1-0.6B"}
MODEL_REGISTRY["sapiens_v1_1b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V1-1B"}
MODEL_REGISTRY["sapiens_v1_2b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V1-2B"}

# Sapiens v2 — safetensors backbones (5 sizes).
MODEL_REGISTRY["sapiens_v2_01b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V2-0.1B"}
MODEL_REGISTRY["sapiens_v2_04b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V2-0.4B"}
MODEL_REGISTRY["sapiens_v2_08b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V2-0.8B"}
MODEL_REGISTRY["sapiens_v2_1b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V2-1B"}
MODEL_REGISTRY["sapiens_v2_5b"] = {
    "class": Sapiens, "model_id_mapping": "SAPIENS-V2-5B"}
