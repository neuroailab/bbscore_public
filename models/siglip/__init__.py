from models import MODEL_REGISTRY
from .siglip import SigLIP

MODEL_REGISTRY["siglip_base_224"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP-BASE-224"}
MODEL_REGISTRY["siglip_large_256"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP-LARGE-256"}
MODEL_REGISTRY["siglip_so400m_384"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP-SO400M-384"}
MODEL_REGISTRY["siglip2_base_224"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP2-BASE-224"}
MODEL_REGISTRY["siglip2_large_256"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP2-LARGE-256"}
MODEL_REGISTRY["siglip2_so400m_384"] = {
    "class": SigLIP, "model_id_mapping": "SIGLIP2-SO400M-384"}
