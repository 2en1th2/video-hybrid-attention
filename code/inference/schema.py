"""Trainable tensor names in the original VHA Stage 2 export."""

ATTENTION_PARAMETERS = (
    "A_log", "dt_bias", "a_proj.weight", "b_proj.weight", "gate_proj.weight",
    "phi_q.weight", "phi_k.weight", "phi_v.weight",
)


def expected_names(layers):
    names = set()
    for index in layers:
        block = f"model.blocks.{index}."
        names.update(block + "self_attn." + name for name in ATTENTION_PARAMETERS)
        for projection in ("q", "k", "v"):
            for side in ("A", "B"):
                names.add(f"{block}self_attn.lora_{projection}_{side}")
        for position in (0, 2):
            for side in ("A", "B"):
                names.add(f"{block}ffn.{position}.lora_{side}")
    return names
