from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [x.cpu() for x in torch.cuda.get_rng_state_all()]
    return state


def _as_cpu_byte_tensor(value: Any) -> torch.ByteTensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.tensor(value, dtype=torch.uint8, device="cpu").contiguous()


def restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        raise ValueError("RNG state is missing")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_as_cpu_byte_tensor(state["torch_cpu"]))
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_as_cpu_byte_tensor(x) for x in cuda_state])


def save_full_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[Any],
    epoch: int,
    best_metrics: dict[str, float],
    early_stopping: dict[str, Any],
    history: dict[str, list],
    config: dict[str, Any],
    lineage: dict[str, str],
) -> Path:
    payload = {
        "schema_version": "eyepacs_full_state_v1",
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "best_metrics": dict(best_metrics),
        "early_stopping": dict(early_stopping),
        "history": history,
        "config": config,
        "lineage": lineage,
        "rng_state": capture_rng_state(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_full_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    expected_lineage: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("schema_version") != "eyepacs_full_state_v1":
        raise ValueError("Unsupported or legacy checkpoint schema")
    if expected_lineage:
        actual = payload.get("lineage", {})
        mismatch = {k: (expected_lineage[k], actual.get(k)) for k in expected_lineage if actual.get(k) != expected_lineage[k]}
        if mismatch:
            raise ValueError(f"Checkpoint lineage mismatch: {mismatch}")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return payload
