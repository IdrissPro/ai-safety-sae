from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from src.model_loader import resolve_layer_module
from src.utils.logging import get_logger

log = get_logger(__name__)


TensorLike = torch.Tensor


def _extract_tensor(module_output: Any) -> torch.Tensor:
    """
    Normalize common HF module outputs to a single tensor.
    Handles:
      - Tensor
      - tuple(Tensor, ...)
      - nested tuples where first item is Tensor
    """
    if isinstance(module_output, torch.Tensor):
        return module_output
    if isinstance(module_output, (tuple, list)) and module_output:
        first = module_output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Unsupported hooked output type: {type(module_output)}")


def _replace_tensor(module_output: Any, new_tensor: torch.Tensor) -> Any:
    """
    Return an object with the same outer structure as module_output,
    but with the first tensor replaced by new_tensor.
    """
    if isinstance(module_output, torch.Tensor):
        return new_tensor
    if isinstance(module_output, tuple):
        if not module_output:
            return module_output
        return (new_tensor,) + tuple(module_output[1:])
    if isinstance(module_output, list):
        if not module_output:
            return module_output
        out = list(module_output)
        out[0] = new_tensor
        return out
    raise TypeError(f"Unsupported hooked output type for replacement: {type(module_output)}")


def get_last_token_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Returns shape [batch] with the index of the last non-pad token for each sequence.
    """
    if attention_mask.ndim != 2:
        raise ValueError(f"Expected attention_mask shape [B, T], got {tuple(attention_mask.shape)}")
    lengths = attention_mask.sum(dim=1) - 1
    return lengths.clamp(min=0).long()


def slice_token_window(
    x: torch.Tensor,
    attention_mask: torch.Tensor,
    mode: str = "last",
    last_n: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Slice activations over tokens.

    Args:
        x: [B, T, D]
        attention_mask: [B, T]
        mode: "last" or "last_n"
        last_n: if mode == "last_n", number of valid tokens to keep (right-aligned)

    Returns:
        sliced: [B, 1, D] if mode="last", else [B, N, D]
        valid_mask: [B, 1] or [B, N] marking valid positions
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x shape [B, T, D], got {tuple(x.shape)}")

    mode = str(mode).lower()
    bsz, seqlen, _ = x.shape
    last_pos = get_last_token_positions(attention_mask)

    if mode == "last":
        batch_idx = torch.arange(bsz, device=x.device)
        sliced = x[batch_idx, last_pos].unsqueeze(1)  # [B,1,D]
        valid = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)
        return sliced, valid

    if mode == "last_n":
        n = max(1, int(last_n))
        windows = []
        masks = []
        for i in range(bsz):
            lp = int(last_pos[i].item())
            start = max(0, lp - n + 1)
            chunk = x[i, start : lp + 1]  # [L,D], L<=N
            valid_len = chunk.size(0)
            if valid_len < n:
                pad = torch.zeros((n - valid_len, x.size(-1)), dtype=x.dtype, device=x.device)
                chunk = torch.cat([pad, chunk], dim=0)
                valid = torch.tensor(
                    [False] * (n - valid_len) + [True] * valid_len,
                    dtype=torch.bool,
                    device=x.device,
                )
            else:
                valid = torch.ones((n,), dtype=torch.bool, device=x.device)
            windows.append(chunk.unsqueeze(0))
            masks.append(valid.unsqueeze(0))
        return torch.cat(windows, dim=0), torch.cat(masks, dim=0)

    raise ValueError(f"Unsupported token_window mode: {mode}")


@dataclass
class CapturedBatch:
    layer: int
    module_point: str
    activations: torch.Tensor   # [B, W, D]
    valid_mask: torch.Tensor    # [B, W]
    input_ids: torch.Tensor     # [B, T]
    attention_mask: torch.Tensor  # [B, T]


class ActivationCaptureHook:
    """
    A forward hook that captures a minimal token window from a module output.
    """

    def __init__(self, layer: int, module_point: str, token_mode: str = "last", last_n: int = 8):
        self.layer = int(layer)
        self.module_point = str(module_point)
        self.token_mode = str(token_mode)
        self.last_n = int(last_n)

        self._last_raw_output: Optional[torch.Tensor] = None
        self._last_sliced: Optional[torch.Tensor] = None
        self._last_valid_mask: Optional[torch.Tensor] = None
        self._handle = None

    def clear(self) -> None:
        self._last_raw_output = None
        self._last_sliced = None
        self._last_valid_mask = None

    def attach(self, model: torch.nn.Module) -> None:
        module = resolve_layer_module(model, self.layer, self.module_point)
        self._handle = module.register_forward_hook(self._hook_fn)
        log.info(
            "Attached capture hook: layer=%s module_point=%s module=%s",
            self.layer,
            self.module_point,
            module.__class__.__name__,
        )

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook_fn(self, module: torch.nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        x = _extract_tensor(output)
        if x.ndim != 3:
            raise ValueError(
                f"Expected hooked activation shape [B,T,D], got {tuple(x.shape)} "
                f"at layer={self.layer}, module_point={self.module_point}"
            )
        self._last_raw_output = x.detach()

    def finalize_from_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> CapturedBatch:
        if self._last_raw_output is None:
            raise RuntimeError("No activation captured. Did you run a forward pass after attaching hook?")

        sliced, valid = slice_token_window(
            self._last_raw_output,
            attention_mask=attention_mask,
            mode=self.token_mode,
            last_n=self.last_n,
        )
        self._last_sliced = sliced.detach().cpu()
        self._last_valid_mask = valid.detach().cpu()

        return CapturedBatch(
            layer=self.layer,
            module_point=self.module_point,
            activations=self._last_sliced,
            valid_mask=self._last_valid_mask,
            input_ids=input_ids.detach().cpu(),
            attention_mask=attention_mask.detach().cpu(),
        )


class SAEInterventionHook:
    """
    Inference-time causal edit in SAE latent space.

    For hooked output x:
      z = SAE.encode(x)
      modify z(feature_idx) according to mode/alpha
      x' = SAE.decode(z)
      return x' in place of x

    Supports:
      - suppress: z_i <- (1 - alpha) * z_i, clamped at 0 for alpha>=1
      - steer:    z_i <- z_i + alpha
      - direction_subtract: x <- x - alpha * decoder_weight[i]
      - direction_add:      x <- x + alpha * decoder_weight[i]

    The SAE object is expected to expose:
      - encode(x_flat) -> z_flat
      - decode(z_flat) -> x_recon_flat
      - decoder_directions() -> [F, D] tensor
    """

    def __init__(
        self,
        sae: Any,
        feature_idx: int,
        alpha: float,
        mode: str,
        layer: int,
        module_point: str,
    ):
        self.sae = sae
        self.feature_idx = int(feature_idx)
        self.alpha = float(alpha)
        self.mode = str(mode)
        self.layer = int(layer)
        self.module_point = str(module_point)
        self._handle = None

    def attach(self, model: torch.nn.Module) -> None:
        module = resolve_layer_module(model, self.layer, self.module_point)
        self._handle = module.register_forward_hook(self._hook_fn)
        log.info(
            "Attached intervention hook: layer=%s module_point=%s feature=%s mode=%s alpha=%.4f",
            self.layer,
            self.module_point,
            self.feature_idx,
            self.mode,
            self.alpha,
        )

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook_fn(self, module: torch.nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
        x = _extract_tensor(output)
        if x.ndim != 3:
            raise ValueError(
                f"Expected hooked activation shape [B,T,D], got {tuple(x.shape)} "
                f"for intervention."
            )

        bsz, seqlen, dim = x.shape
        x_flat = x.reshape(bsz * seqlen, dim)

        if self.mode in {"suppress", "steer"}:
            z = self.sae.encode(x_flat)
            if self.feature_idx >= z.size(1):
                raise IndexError(
                    f"feature_idx={self.feature_idx} out of range for latent dim {z.size(1)}"
                )
            if self.mode == "suppress":
                # alpha=1 => full clamp to zero. alpha in (0,1) => partial suppression.
                if self.alpha >= 1.0:
                    z[:, self.feature_idx] = 0.0
                elif self.alpha <= 0.0:
                    pass
                else:
                    z[:, self.feature_idx] = z[:, self.feature_idx] * (1.0 - self.alpha)
            elif self.mode == "steer":
                z[:, self.feature_idx] = z[:, self.feature_idx] + self.alpha
            x_new = self.sae.decode(z).reshape(bsz, seqlen, dim)
            return _replace_tensor(output, x_new)

        if self.mode in {"direction_subtract", "direction_add"}:
            directions = self.sae.decoder_directions()
            if self.feature_idx >= directions.size(0):
                raise IndexError(
                    f"feature_idx={self.feature_idx} out of range for decoder directions "
                    f"{directions.size(0)}"
                )
            d = directions[self.feature_idx].to(x.device, dtype=x.dtype).view(1, 1, dim)
            if self.mode == "direction_subtract":
                x_new = x - self.alpha * d
            else:
                x_new = x + self.alpha * d
            return _replace_tensor(output, x_new)

        raise ValueError(
            f"Unsupported intervention mode: {self.mode}. "
            f"Use suppress|steer|direction_subtract|direction_add"
        )


def run_forward_with_capture(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    capture_hooks: List[ActivationCaptureHook],
) -> List[CapturedBatch]:
    """
    Runs a forward pass and returns one CapturedBatch per hook.

    Assumes hooks were already attached.
    """
    for h in capture_hooks:
        h.clear()

    device = next(model.parameters()).device
    with torch.no_grad():
        _ = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        )

    batches = [
        h.finalize_from_batch(input_ids=input_ids, attention_mask=attention_mask)
        for h in capture_hooks
    ]
    return batches


def attach_capture_hooks_from_config(
    model: torch.nn.Module,
    config: Dict[str, Any],
) -> List[ActivationCaptureHook]:
    act_cfg = config.get("activations", {}) or {}
    hook_cfg = act_cfg.get("hook", {}) or {}
    token_cfg = act_cfg.get("token_window", {}) or {}

    layers = list(hook_cfg.get("layers", []))
    if not layers:
        raise ValueError("activations.hook.layers must contain at least one layer index.")

    module_point = str(hook_cfg.get("module_point", "mlp_out"))
    token_mode = str(token_cfg.get("mode", "last"))
    last_n = int(token_cfg.get("last_n", 8))

    hooks: List[ActivationCaptureHook] = []
    for layer in layers:
        h = ActivationCaptureHook(
            layer=int(layer),
            module_point=module_point,
            token_mode=token_mode,
            last_n=last_n,
        )
        h.attach(model)
        hooks.append(h)
    return hooks


def detach_hooks(hooks: List[Any]) -> None:
    for h in hooks:
        try:
            h.detach()
        except Exception as exc:
            log.warning("Failed to detach hook %s: %s", type(h).__name__, exc)