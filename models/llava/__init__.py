from models import MODEL_REGISTRY
from .llava import LlaVA

MODEL_REGISTRY["llava_1_5_7b"] = {
    "class": LlaVA, "model_id_mapping": "LLAVA-1.5-7B"}
MODEL_REGISTRY["llava_1_5_13b"] = {
    "class": LlaVA, "model_id_mapping": "LLAVA-1.5-13B"}
MODEL_REGISTRY["llava_next_mistral_7b"] = {
    "class": LlaVA, "model_id_mapping": "LLAVA-NEXT-MISTRAL-7B"}
MODEL_REGISTRY["llava_next_vicuna_7b"] = {
    "class": LlaVA, "model_id_mapping": "LLAVA-NEXT-VICUNA-7B"}
