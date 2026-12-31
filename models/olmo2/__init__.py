from models import MODEL_REGISTRY
from .olmo2 import OLMo2

MODEL_REGISTRY["olmo2_7b"] = {
    "class": OLMo2, "model_id_mapping": "OLMo2-7B"}

# Full-sequence variant: keeps the entire (B, T, D) token block instead of the
# last-word reduction. Distinct identifier so its pkls do not collide with the
# last-word olmo2_7b results.
MODEL_REGISTRY["olmo2_7b_full"] = {
    "class": OLMo2, "model_id_mapping": "OLMo2-7B-full"}
