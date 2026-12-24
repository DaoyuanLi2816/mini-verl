"""Optional single-GPU VRAM preflight bridge to ``canifinetune``.

Torch-free and zero-dependency at import time. When ``canifinetune`` is
installed, delegates to its calibrated single-GPU estimator; otherwise falls
back to a transparent parameter-count heuristic and suggests installing
``canifinetune`` for hardware-calibrated estimates.
"""

from __future__ import annotations

from typing import Any

__all__ = ["estimate_single_gpu_fit"]


def estimate_single_gpu_fit(
    model_id: str,
    *,
    gpu_vram_gib: float,
    parameter_count: int | None = None,
    quantization: str = "nf4",
    lora_enabled: bool = True,
    seq_len: int = 1024,
) -> dict[str, Any]:
    """Estimate whether a single-GPU RL/OPD actor fits inside ``gpu_vram_gib``."""
    try:
        import canifinetune  # type: ignore[import-not-found]
    except ImportError:
        canifinetune = None

    if canifinetune is not None and hasattr(canifinetune, "estimate"):
        try:
            method = (
                "qlora"
                if quantization == "nf4" and lora_enabled
                else ("lora" if lora_enabled else "full")
            )
            est = canifinetune.estimate(
                model=model_id,
                method=method,
                seq_len=seq_len,
                gpu_vram_gb=gpu_vram_gib,
            )
            est_dict = est.to_dict() if hasattr(est, "to_dict") else dict(est)
            return {
                "advisor": "canifinetune",
                "installed": True,
                "model_id": model_id,
                "gpu_vram_gib": gpu_vram_gib,
                "estimate": est_dict,
            }
        except Exception:
            pass

    if parameter_count is None or parameter_count <= 0:
        return {
            "advisor": "heuristic",
            "installed": canifinetune is not None,
            "model_id": model_id,
            "gpu_vram_gib": gpu_vram_gib,
            "fits": None,
            "hint": "Install `pip install canifinetune` for calibrated single-GPU VRAM preflight.",
        }

    if quantization == "nf4" and lora_enabled:
        bytes_per_param = 0.75
    elif lora_enabled:
        bytes_per_param = 2.2
    else:
        bytes_per_param = 8.0
    weights_gib = parameter_count * bytes_per_param / (1024**3)
    activation_reserve_gib = 1.5 + 0.5 * (seq_len / 1024.0)
    estimated_peak_gib = round(weights_gib + activation_reserve_gib, 2)
    return {
        "advisor": "heuristic",
        "installed": canifinetune is not None,
        "model_id": model_id,
        "gpu_vram_gib": gpu_vram_gib,
        "estimated_peak_gib": estimated_peak_gib,
        "fits": estimated_peak_gib <= gpu_vram_gib * 0.92,
        "hint": "Install `pip install canifinetune` for calibrated multi-GPU VRAM preflight.",
    }
