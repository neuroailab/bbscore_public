from models import MODEL_REGISTRY
from .openclip import OpenCLIP

MODEL_REGISTRY["openclip_laion_vit_l_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-LAION-VIT-L-14"}
MODEL_REGISTRY["openclip_laion_vit_h_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-LAION-VIT-H-14"}
MODEL_REGISTRY["openclip_laion_vit_g_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-LAION-VIT-G-14"}
MODEL_REGISTRY["openclip_dfn_vit_l_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-DFN-VIT-L-14"}
MODEL_REGISTRY["openclip_dfn_vit_h_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-DFN-VIT-H-14"}
MODEL_REGISTRY["openclip_metaclip_vit_l_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-METACLIP-VIT-L-14"}
MODEL_REGISTRY["openclip_metaclip_vit_h_14"] = {
    "class": OpenCLIP, "model_id_mapping": "OPENCLIP-METACLIP-VIT-H-14"}
