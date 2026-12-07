"""Internal operations used by VHA inference attention."""

from ._kernels import (
    fused_output as gated_output,
    fused_rope as apply_rotary,
    fused_system as build_write_system,
    fused_weighted as weight_kv,
)

__all__ = ["apply_rotary", "build_write_system", "gated_output", "weight_kv"]
