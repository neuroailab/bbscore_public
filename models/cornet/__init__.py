from models import MODEL_REGISTRY
from .cornet import CORNET

# Register CORnet-Z
MODEL_REGISTRY["cornet_z"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-Z"
}

# Register CORnet-RT
MODEL_REGISTRY["cornet_rt"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT"
}

# Register CORnet-RT aligned variants (one Identity-routed output per visual area)
MODEL_REGISTRY["cornet_rt_v1"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V1"
}
MODEL_REGISTRY["cornet_rt_v2"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V2"
}
MODEL_REGISTRY["cornet_rt_v4"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V4"
}
MODEL_REGISTRY["cornet_rt_it"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-IT"
}
MODEL_REGISTRY["cornet_rt_decoder"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-DECODER"
}

# Register CORnet-RT "final-firing" variants (one Identity-routed output per area,
# emitting only the settled-state pass — pair with temporal_ridge).
MODEL_REGISTRY["cornet_rt_v1_final"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V1-FINAL"
}
MODEL_REGISTRY["cornet_rt_v4_final"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V4-FINAL"
}
MODEL_REGISTRY["cornet_rt_it_final"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-IT-FINAL"
}

# Register CORnet-RT "first-firing" variants (one Identity-routed output per area,
# emitting only the first post-cascade pass — pair with temporal_ridge).
MODEL_REGISTRY["cornet_rt_v1_first"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V1-FIRST"
}
MODEL_REGISTRY["cornet_rt_v2_first"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V2-FIRST"
}
MODEL_REGISTRY["cornet_rt_v4_first"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V4-FIRST"
}
MODEL_REGISTRY["cornet_rt_it_first"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-IT-FIRST"
}
MODEL_REGISTRY["cornet_rt_decoder_first"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-DECODER-FIRST"
}

# Register CORnet-RT "third-firing" variants (one Identity-routed output per area,
# emitting only the 3rd post-cascade pass — pair with temporal_ridge).
MODEL_REGISTRY["cornet_rt_v1_third"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V1-THIRD"
}
MODEL_REGISTRY["cornet_rt_v2_third"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V2-THIRD"
}
MODEL_REGISTRY["cornet_rt_v4_third"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V4-THIRD"
}
MODEL_REGISTRY["cornet_rt_it_third"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-IT-THIRD"
}
MODEL_REGISTRY["cornet_rt_decoder_third"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-DECODER-THIRD"
}

# Register CORnet-RT "fifth-firing" variants (one Identity-routed output per area,
# emitting only the 5th post-cascade pass — pair with temporal_ridge).
MODEL_REGISTRY["cornet_rt_v1_fifth"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V1-FIFTH"
}
MODEL_REGISTRY["cornet_rt_v2_fifth"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V2-FIFTH"
}
MODEL_REGISTRY["cornet_rt_v4_fifth"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-V4-FIFTH"
}
MODEL_REGISTRY["cornet_rt_it_fifth"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-IT-FIFTH"
}
MODEL_REGISTRY["cornet_rt_decoder_fifth"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-RT-DECODER-FIFTH"
}

# Register CORnet-S
MODEL_REGISTRY["cornet_s"] = {
    "class": CORNET,
    "model_id_mapping": "CORNET-S"
}
