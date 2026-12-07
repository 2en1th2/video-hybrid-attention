"""Deterministic CUDA kernels for the Wan backbone."""

import functools
import inspect
import os


POLICY = {"torch_deterministic_algorithms": True, "warn_only": False,
          "cublas_workspace_config": ":4096:8", "cudnn_deterministic": True,
          "cudnn_benchmark": False, "wan_flash_attention_deterministic": True}


def configure_torch():
    import torch
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != POLICY["cublas_workspace_config"]:
        raise ValueError("Deterministic cuBLAS policy must precede CUDA initialization")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def deterministic_call(function):
    signature = inspect.signature(function)
    if "deterministic" not in signature.parameters:
        raise ValueError("Unexpected frozen attention signature")

    @functools.wraps(function)
    def forward(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if "deterministic" in bound.arguments and bound.arguments["deterministic"] is not True:
            raise ValueError("Non-deterministic attention explicitly requested")
        bound.arguments["deterministic"] = True
        return function(*bound.args, **bound.kwargs)

    return forward


def install_attention_adapters():
    from wan.modules import attention, causal_model, model
    aliases = [(model, "flash_attention", attention.flash_attention),
               (causal_model, "attention", attention.attention)]
    for module, name, original in aliases:
        if getattr(module, name) is not original:
            raise ValueError("Frozen attention alias already changed")
    for module, name, original in aliases:
        setattr(module, name, deterministic_call(original))
    return ["wan.modules.model.flash_attention", "wan.modules.causal_model.attention"]
