from models import MODEL_REGISTRY
from .hiera import Hiera

MODEL_REGISTRY["hiera_tiny_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-TINY-224"}
MODEL_REGISTRY["hiera_small_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-SMALL-224"}
MODEL_REGISTRY["hiera_base_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-BASE-224"}
MODEL_REGISTRY["hiera_base_plus_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-BASE-PLUS-224"}
MODEL_REGISTRY["hiera_large_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-LARGE-224"}
MODEL_REGISTRY["hiera_huge_224"] = {
    "class": Hiera, "model_id_mapping": "HIERA-HUGE-224"}
