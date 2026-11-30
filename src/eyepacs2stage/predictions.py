from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = (
    "y_true", "y_prob", "y_pred", "patient_id", "eye", "dr_grade",
    "image_name", "image_path", "manifest_row",
)


@dataclass
class PredictionBuffer:
    values: dict[str, list] = field(default_factory=lambda: {k: [] for k in REQUIRED_KEYS})

    def add_batch(self, *, y_true, y_prob, metadata: dict[str, Any], threshold: float) -> None:
        y_true = np.asarray(y_true).reshape(-1)
        y_prob = np.asarray(y_prob).reshape(-1)
        if len(y_true) != len(y_prob):
            raise ValueError("y_true and y_prob length mismatch")
        self.values["y_true"].extend(y_true.astype(np.int8).tolist())
        self.values["y_prob"].extend(y_prob.astype(np.float64).tolist())
        self.values["y_pred"].extend((y_prob >= threshold).astype(np.int8).tolist())
        for key in REQUIRED_KEYS[3:]:
            batch = metadata[key]
            if hasattr(batch, "detach"):
                batch = batch.detach().cpu().numpy()
            self.values[key].extend(np.asarray(batch).reshape(-1).tolist())

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in self.values.items()}


def save_prediction_npz(path: str | Path, arrays: dict[str, np.ndarray], *, metadata: dict[str, Any]) -> Path:
    missing = [k for k in REQUIRED_KEYS if k not in arrays]
    if missing:
        raise ValueError(f"Prediction arrays missing keys: {missing}")
    lengths = {k: len(np.asarray(arrays[k]).reshape(-1)) for k in REQUIRED_KEYS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Prediction key length mismatch: {lengths}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: np.asarray(arrays[k]) for k in REQUIRED_KEYS}
    for key, value in metadata.items():
        payload[f"meta_{key}"] = np.asarray(value)
    np.savez_compressed(path, **payload)
    return path


def validate_prediction_npz(path: str | Path, *, expected_rows: int | None = None) -> dict[str, Any]:
    with np.load(Path(path), allow_pickle=False) as data:
        missing = [k for k in REQUIRED_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"Missing prediction keys: {missing}")
        lengths = {k: len(np.asarray(data[k]).reshape(-1)) for k in REQUIRED_KEYS}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Length mismatch: {lengths}")
        n = next(iter(lengths.values()))
        if expected_rows is not None and n != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows, found {n}")
        probs = np.asarray(data["y_prob"], dtype=float)
        if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
            raise ValueError("Probabilities must be finite and inside [0,1]")
        rows = np.asarray(data["manifest_row"])
        if len(np.unique(rows)) != len(rows):
            raise ValueError("Duplicate manifest_row values")
        return {"rows": int(n), "keys": sorted(data.files), "decision": "PASS"}
