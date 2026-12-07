"""Exact Full-vs-Hybrid pairing used by ARL2 Stage 1.

The wrapper returns the frozen Full-Attention result to the surrounding Wan
block, while computing a side-branch Hybrid result from the exact same input.
Consequently, the rest of the network remains on the teacher trajectory and
the only gradient path is the local attention-output MSE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


STAGE1_TRAINABLE_ROOTS: Tuple[str, ...] = (
    "a_proj",
    "b_proj",
    "A_log",
    "dt_bias",
    "phi_q",
    "phi_k",
    "phi_v",
    "gate_proj",
)

SHARED_ROOTS: Tuple[str, ...] = (
    "q",
    "k",
    "v",
    "o",
    "norm_q",
    "norm_k",
)


def _parameter_root(name: str) -> str:
    return name.split(".", 1)[0]


def configure_stage1_trainables(student: nn.Module) -> List[nn.Parameter]:
    """Freeze copied Full parameters and keep GDN optimizer masters in FP32.

    The surrounding Wan model runs under bf16 autocast, but AdamW has no
    implicit FP32 master copy.  Leaving the trainable parameters in bf16 can
    quantize valid O(1e-5) updates to zero (especially A_log, dt_bias and the
    identity-initialized phi projections).  Only the Stage-1 whitelist is
    promoted; copied/frozen Full-attention parameters remain bf16.
    """
    student.requires_grad_(False)
    selected: List[nn.Parameter] = []
    selected_names: List[str] = []
    for name, parameter in student.named_parameters():
        if _parameter_root(name) in STAGE1_TRAINABLE_ROOTS:
            parameter.requires_grad_(True)
            if parameter.is_floating_point() and parameter.dtype != torch.float32:
                with torch.no_grad():
                    parameter.data = parameter.data.to(dtype=torch.float32)
            selected.append(parameter)
            selected_names.append(name)

    present_roots = {_parameter_root(name) for name in selected_names}
    missing = set(STAGE1_TRAINABLE_ROOTS) - present_roots
    if missing:
        raise RuntimeError(
            "HybridBlockAttention is missing Stage-1 parameters: "
            + ", ".join(sorted(missing))
        )

    leaked = [
        name
        for name, parameter in student.named_parameters()
        if parameter.requires_grad
        and _parameter_root(name) not in STAGE1_TRAINABLE_ROOTS
    ]
    if leaked:
        raise RuntimeError(f"Unexpected Stage-1 trainable parameters: {leaked}")
    return selected


@dataclass(frozen=True)
class Stage1BatchMetrics:
    mse: float
    relative_mse: float
    teacher_rms: float
    hybrid_rms: float
    calls: int = 1
    diagnostics: Mapping[str, float] = field(default_factory=dict)


class Stage1DistillAttention(nn.Module):
    """Pair one frozen Full attention with one trainable Hybrid candidate."""

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        layer_id: int,
        loss_scope: str = "all",
    ) -> None:
        super().__init__()
        if loss_scope not in {"all", "noisy"}:
            raise ValueError("loss_scope must be 'all' or 'noisy'")
        self.teacher = teacher.requires_grad_(False)
        self.student = student
        self.layer_id = int(layer_id)
        self.loss_scope = loss_scope
        configure_stage1_trainables(self.student)
        self._pending_losses: List[torch.Tensor] = []
        self._pending_loss_scalars: List[float] = []
        self._last_consumed_loss_scalar: float | None = None
        self._pending_metrics: List[Stage1BatchMetrics] = []
        self._side_branch_enabled = True
        self._local_backward_scale = None
        self._diagnostics_enabled = False
        self.configure_diagnostics(enabled=False)
        self.teacher.eval()

    def train(self, mode: bool = True):
        # Full is always frozen/eval; only Hybrid changes training mode.
        super().train(mode)
        self.teacher.eval()
        self.student.train(mode)
        return self

    @staticmethod
    def _select_noisy_half(
        tensor: torch.Tensor, seq_lens: torch.Tensor
    ) -> torch.Tensor:
        clean_length = int(seq_lens[0].item())
        if tensor.shape[1] != 2 * clean_length:
            raise RuntimeError(
                "loss_scope='noisy' requires teacher-forcing input with "
                f"L=2*seq_len, got L={tensor.shape[1]}, seq_len={clean_length}"
            )
        return tensor[:, clean_length:]

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
    ):
        if kv_cache is not None:
            raise RuntimeError(
                "Shared Stage 1 must use the no-cache training path; "
                "received kv_cache."
            )

        args = (
            x,
            seq_lens,
            grid_sizes,
            freqs,
            block_mask,
            None,
            current_start,
            cache_start,
        )
        with torch.no_grad():
            teacher_output = self.teacher(*args)

        # A shared-Teacher worker can carry candidates whose checkpoints are
        # ahead of the current deterministic sample.  Those candidates stay
        # resident but skip their side branch until the shared stream catches
        # up, preserving the exact per-layer sample/update index.
        if not self._side_branch_enabled:
            return teacher_output

        hybrid_output = self.student(*args)

        teacher_for_loss = teacher_output
        hybrid_for_loss = hybrid_output
        if self.loss_scope == "noisy":
            teacher_for_loss = self._select_noisy_half(teacher_output, seq_lens)
            hybrid_for_loss = self._select_noisy_half(hybrid_output, seq_lens)

        # ARL2: ||Y_hyb-Y_full||_F^2/(L*d). float32 stabilizes reduction.
        teacher_float = teacher_for_loss.detach().float()
        hybrid_float = hybrid_for_loss.float()
        loss = F.mse_loss(hybrid_float, teacher_float, reduction="mean")
        # The local MSE is already scalar.  Materialize it exactly once for the
        # fail-closed finite check, then reuse the same host value for the
        # per-step loss ledger and optional diagnostics.  This avoids adding a
        # second CUDA synchronization merely to record every optimizer step.
        loss_scalar = float(loss.detach().item())
        if not math.isfinite(loss_scalar):
            raise FloatingPointError(
                f"Non-finite Stage-1 local MSE at layer {self.layer_id}"
            )
        # Optional detached observer: temporal diagnostics never alter the loss.
        observer = getattr(self, "temporal_observer", None)
        if observer is not None:
            with torch.no_grad():
                observer(teacher_float, hybrid_float.detach(), grid_sizes)
        if self._local_backward_scale is not None:
            (loss * self._local_backward_scale).backward()
            self._pending_losses.append(loss.detach())
        else:
            self._pending_losses.append(loss)
        self._pending_loss_scalars.append(loss_scalar)

        if self._diagnostics_enabled:
            with torch.no_grad():
                teacher_energy = teacher_float.square().mean()
                hybrid_energy = hybrid_float.detach().square().mean()
                relative_mse = loss.detach() / teacher_energy.clamp_min(1e-12)
                self._pending_metrics.append(
                    Stage1BatchMetrics(
                        mse=loss_scalar,
                        relative_mse=float(relative_mse.item()),
                        teacher_rms=float(teacher_energy.sqrt().item()),
                        hybrid_rms=float(hybrid_energy.sqrt().item()),
                        diagnostics={
                            key: float(value)
                            for key, value in (
                                getattr(self.student, "latest_diagnostics", None)
                                or {}
                            ).items()
                            if isinstance(value, (int, float))
                        },
                    )
                )

        # Downstream blocks remain exactly on the Full-Attention trajectory.
        return teacher_output

    def consume_loss(self) -> torch.Tensor:
        if not self._pending_losses:
            raise RuntimeError(
                f"No Stage-1 loss recorded for layer {self.layer_id}; "
                "the model forward did not execute the wrapped self-attention."
            )
        loss = torch.stack(self._pending_losses).mean()
        self._last_consumed_loss_scalar = (
            sum(self._pending_loss_scalars) / len(self._pending_loss_scalars)
        )
        self._pending_losses.clear()
        self._pending_loss_scalars.clear()
        return loss

    def consume_loss_scalar(self) -> float:
        """Return the host scalar paired with the most recent consume_loss()."""
        if self._last_consumed_loss_scalar is None:
            raise RuntimeError(
                f"No consumed Stage-1 loss scalar for layer {self.layer_id}"
            )
        value = self._last_consumed_loss_scalar
        self._last_consumed_loss_scalar = None
        return value

    def consume_metrics(self) -> Stage1BatchMetrics:
        if not self._pending_metrics:
            raise RuntimeError(f"No Stage-1 metrics recorded for layer {self.layer_id}")
        metrics = self._pending_metrics
        self._pending_metrics = []
        total_calls = sum(item.calls for item in metrics)
        diagnostic_keys = sorted(
            {key for item in metrics for key in item.diagnostics}
        )
        return Stage1BatchMetrics(
            mse=sum(item.mse * item.calls for item in metrics) / total_calls,
            relative_mse=sum(item.relative_mse * item.calls for item in metrics)
            / total_calls,
            teacher_rms=sum(item.teacher_rms * item.calls for item in metrics)
            / total_calls,
            hybrid_rms=sum(item.hybrid_rms * item.calls for item in metrics)
            / total_calls,
            calls=total_calls,
            diagnostics={
                key: sum(
                    item.diagnostics[key] * item.calls
                    for item in metrics
                    if key in item.diagnostics
                )
                / sum(item.calls for item in metrics if key in item.diagnostics)
                for key in diagnostic_keys
            },
        )

    def clear_pending(self) -> None:
        self._pending_losses.clear()
        self._pending_loss_scalars.clear()
        self._last_consumed_loss_scalar = None
        self._pending_metrics.clear()

    def configure_side_branch(
        self,
        *,
        enabled: bool,
        local_backward_scale: float | None = None,
    ) -> None:
        """Configure one forward without coupling candidate gradients.

        ``local_backward_scale`` performs the candidate-only backward while
        the wrapper is executing.  Since the student output is never returned
        downstream, this frees each local Hybrid graph before the next Wan
        layer runs and keeps shared-forward memory approximately constant.
        """
        if local_backward_scale is not None and local_backward_scale <= 0:
            raise ValueError("local_backward_scale must be positive")
        if not enabled and local_backward_scale is not None:
            raise ValueError("A disabled side branch cannot run backward")
        self._side_branch_enabled = bool(enabled)
        self._local_backward_scale = local_backward_scale

    def configure_diagnostics(self, *, enabled: bool) -> None:
        """Control expensive per-forward metric materialization.

        The training objective is always computed.  When disabled, neither
        Full/Hybrid RMS reductions nor Frame-GDN gate samples are materialized, and
        no metric scalar is synchronized from CUDA.
        """
        self._diagnostics_enabled = bool(enabled)
        setter = getattr(self.student, "set_diagnostics_enabled", None)
        if callable(setter):
            setter(self._diagnostics_enabled)
        elif hasattr(self.student, "diagnostics_enabled"):
            self.student.diagnostics_enabled = self._diagnostics_enabled
        if not self._diagnostics_enabled and hasattr(
            self.student, "latest_diagnostics"
        ):
            self.student.latest_diagnostics = None

    @property
    def trainable_named_parameters(self) -> Dict[str, nn.Parameter]:
        return {
            name: parameter
            for name, parameter in self.student.named_parameters()
            if parameter.requires_grad
        }


def _resolve_backbone_and_blocks(model: nn.Module):
    candidates = [model]
    for first in ("module", "model", "generator"):
        child = getattr(model, first, None)
        if isinstance(child, nn.Module):
            candidates.append(child)
            nested = getattr(child, "model", None)
            if isinstance(nested, nn.Module):
                candidates.append(nested)
    for candidate in candidates:
        blocks = getattr(candidate, "blocks", None)
        if isinstance(blocks, nn.ModuleList):
            return candidate, blocks
    raise TypeError(
        "Could not locate CausalWanModel.blocks. Expected the model itself or "
        "one of .model/.module/.generator to contain a ModuleList named blocks."
    )


def _disable_gradient_checkpointing(model: nn.Module) -> None:
    # Side loss retains only one Hybrid graph. Checkpointing would recompute the
    # wrapper and can duplicate the recorded local loss.
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = False


def inject_stage1_distillation(
    model: nn.Module,
    layer_id: int,
    num_frame_per_block: int,
    loss_scope: str = "all",
    hybrid_cls=None,
) -> Stage1DistillAttention:
    """Replace exactly one self-attention with a Full/Hybrid Stage-1 pair."""
    _, blocks = _resolve_backbone_and_blocks(model)
    if layer_id < 0 or layer_id >= len(blocks):
        raise IndexError(f"layer_id={layer_id} outside [0, {len(blocks) - 1}]")
    if isinstance(blocks[layer_id].self_attn, Stage1DistillAttention):
        raise RuntimeError(f"Layer {layer_id} is already wrapped for Stage 1")

    if hybrid_cls is None:
        from wan.modules.hybrid_attention import HybridBlockAttention

        hybrid_cls = HybridBlockAttention

    # Re-freezing the backbone is safe when several candidates are installed,
    # but it also freezes earlier students. Restore the whitelist on every
    # existing wrapper below so all candidates remain independently trainable.
    existing_wrappers = collect_stage1_wrappers(model)
    model.requires_grad_(False)
    model.eval()
    _disable_gradient_checkpointing(model)

    teacher = blocks[layer_id].self_attn
    student = hybrid_cls.from_teacher(
        teacher, num_frame_per_block=num_frame_per_block
    )
    reference = next(teacher.parameters())
    student = student.to(device=reference.device, dtype=reference.dtype)
    wrapper = Stage1DistillAttention(
        teacher=teacher,
        student=student,
        layer_id=layer_id,
        loss_scope=loss_scope,
    )
    blocks[layer_id].self_attn = wrapper
    for installed in [*existing_wrappers, wrapper]:
        configure_stage1_trainables(installed.student)
    wrapper.train(True)
    return wrapper


def collect_stage1_wrappers(model: nn.Module) -> List[Stage1DistillAttention]:
    return [
        module
        for module in model.modules()
        if isinstance(module, Stage1DistillAttention)
    ]


def split_weight_decay_parameters(
    wrapper: Stage1DistillAttention,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, parameter in wrapper.trainable_named_parameters.items():
        if name in {"A_log", "dt_bias"} or getattr(
            parameter, "_no_weight_decay", False
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return decay, no_decay
