from models import MODEL_REGISTRY
from .pythia import Pythia

MODEL_REGISTRY["pythia_160m"] = {
    "class": Pythia, "model_id_mapping": "Pythia-160M"}
MODEL_REGISTRY["pythia_410m"] = {
    "class": Pythia, "model_id_mapping": "Pythia-410M"}
MODEL_REGISTRY["pythia_1_4b"] = {
    "class": Pythia, "model_id_mapping": "Pythia-1.4B"}
MODEL_REGISTRY["pythia_2_8b"] = {
    "class": Pythia, "model_id_mapping": "Pythia-2.8B"}
MODEL_REGISTRY["pythia_6_9b"] = {
    "class": Pythia, "model_id_mapping": "Pythia-6.9B"}

# Full-sequence variants: keep the entire (B, T, D) token block instead of the
# last-word reduction. Distinct identifiers so their pkls do not collide with
# the last-word pythia results.
MODEL_REGISTRY["pythia_160m_full"] = {
    "class": Pythia, "model_id_mapping": "Pythia-160M-full"}
MODEL_REGISTRY["pythia_410m_full"] = {
    "class": Pythia, "model_id_mapping": "Pythia-410M-full"}
MODEL_REGISTRY["pythia_1_4b_full"] = {
    "class": Pythia, "model_id_mapping": "Pythia-1.4B-full"}
