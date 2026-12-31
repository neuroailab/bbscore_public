from models import MODEL_REGISTRY
from .llama3 import LLAMA3

MODEL_REGISTRY["llama3"] = {
    "class": LLAMA3, "model_id_mapping": "Llama3"}

# Full-sequence variant: keeps the entire (B, T, D) token block instead of the
# last-word reduction. Distinct identifier so its pkls do not collide with the
# last-word llama3 results.
MODEL_REGISTRY["llama3_full"] = {
    "class": LLAMA3, "model_id_mapping": "Llama3-full"}
