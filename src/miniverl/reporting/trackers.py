"""Optional, zero-core-dependency experiment metric trackers (W&B, TensorBoard).

This module is strictly torch-free, wandb-free, and tensorboard-free at import
time. Third-party tracking libraries are imported lazily only when explicitly
enabled in ``report.trackers``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from miniverl.errors import MissingDependencyError

__all__ = [
    "MetricTracker",
    "WandbTracker",
    "TensorBoardTracker",
    "CompositeTracker",
    "flatten_numeric_metrics",
    "build_trackers",
]


@runtime_checkable
class MetricTracker(Protocol):
    """Minimal structured metric sink for training and evaluation records."""

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None: ...

    def close(self) -> None: ...


def flatten_numeric_metrics(
    payload: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, float]:
    """Extract finite numeric scalar fields into a flat ``slash/separated`` map."""
    out: dict[str, float] = {}
    for key, value in payload.items():
        if key in {"ts", "phase"}:
            continue
        full = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            fval = float(value)
            if math.isfinite(fval):
                out[full] = fval
        elif isinstance(value, Mapping):
            out.update(flatten_numeric_metrics(value, prefix=full))
    return out


class WandbTracker:
    """Lazy Weights & Biases tracker."""

    def __init__(
        self,
        *,
        project: str,
        name: str | None = None,
        entity: str | None = None,
        mode: str = "online",
        dir_path: Path | None = None,
        config: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
    ) -> None:
        try:
            import wandb
        except ImportError as exc:
            raise MissingDependencyError(
                "wandb",
                "tracking",
                "Weights & Biases logging (`report.trackers: ['wandb']`)",
            ) from exc
        self._wandb = wandb
        self._run = wandb.init(
            project=project,
            name=name,
            entity=entity,
            mode=mode,
            dir=str(dir_path) if dir_path is not None else None,
            config=dict(config) if config is not None else None,
            tags=list(tags) if tags else None,
            reinit=True,
        )

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        flat = flatten_numeric_metrics(metrics)
        if flat and self._run is not None:
            self._run.log(flat, step=step)

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None


class TensorBoardTracker:
    """Lazy TensorBoard scalar tracker using torch or tensorboardX."""

    def __init__(self, log_dir: str | Path) -> None:
        writer_cls: Any | None = None
        for mod_name in ("torch.utils.tensorboard", "tensorboardX"):
            try:
                module = __import__(mod_name, fromlist=["SummaryWriter"])
                writer_cls = getattr(module, "SummaryWriter", None)
                if writer_cls is not None:
                    break
            except ImportError:
                continue
        if writer_cls is None:
            raise MissingDependencyError(
                "tensorboard",
                "tracking",
                "TensorBoard logging (`report.trackers: ['tensorboard']`)",
            )
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.log_dir = path
        self._writer = writer_cls(log_dir=str(path))

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        if self._writer is None:
            return
        flat = flatten_numeric_metrics(metrics)
        for key, value in flat.items():
            self._writer.add_scalar(key, value, global_step=step)
        self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None


class CompositeTracker:
    """Fan out scalar metrics to zero or more enabled trackers."""

    def __init__(self, trackers: Sequence[MetricTracker] = ()) -> None:
        self._trackers: list[MetricTracker] = list(trackers)

    @property
    def enabled(self) -> bool:
        return bool(self._trackers)

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        for tracker in self._trackers:
            tracker.log(metrics, step=step)

    def close(self) -> None:
        errors: list[BaseException] = []
        for tracker in self._trackers:
            try:
                tracker.close()
            except BaseException as exc:  # pragma: no cover - cleanup path
                errors.append(exc)
        self._trackers.clear()
        if errors:
            raise errors[0]


def build_trackers(
    config: Any,
    *,
    run_dir: Path,
    run_id: str,
) -> CompositeTracker:
    """Instantiate configured trackers (no-op when ``report.trackers`` is empty)."""
    report = getattr(config, "report", None)
    requested = list(getattr(report, "trackers", None) or [])
    if not requested:
        return CompositeTracker()
    trackers: list[MetricTracker] = []
    try:
        for kind in requested:
            if kind == "wandb":
                project = getattr(report, "wandb_project", None) or getattr(
                    getattr(config, "run", None), "name", "miniverl"
                )
                trackers.append(
                    WandbTracker(
                        project=str(project),
                        name=getattr(report, "wandb_run_name", None) or run_id,
                        entity=getattr(report, "wandb_entity", None),
                        mode=str(getattr(report, "wandb_mode", "online")),
                        dir_path=run_dir,
                        config=config.model_dump(mode="json")
                        if hasattr(config, "model_dump")
                        else None,
                        tags=list(getattr(getattr(config, "run", None), "tags", None) or []),
                    )
                )
            elif kind == "tensorboard":
                tb_dir = getattr(report, "tensorboard_dir", None) or (run_dir / "tensorboard")
                trackers.append(TensorBoardTracker(tb_dir))
    except BaseException:
        CompositeTracker(trackers).close()
        raise
    return CompositeTracker(trackers)
