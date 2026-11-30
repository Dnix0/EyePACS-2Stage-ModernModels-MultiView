from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

PROTECTED_SPLITS = frozenset({"internal_test", "external_holdout"})
TASKS = {
    "direct": ("direct_target_geq2", None),
    "stage1": ("stage1_target_geq1", None),
    "stage2": ("stage2_target_geq2", "stage2_eligible"),
}
REQUIRED_COLUMNS = {
    "image", "image_path", "patient_id", "eye", "dr_grade", "split",
    "stage1_target_geq1", "stage2_eligible", "stage2_target_geq2",
    "direct_target_geq2",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    target_column: str
    eligible_column: Optional[str]

    @classmethod
    def from_name(cls, name: str) -> "TaskSpec":
        name = name.lower().strip()
        if name not in TASKS:
            raise ValueError(f"Unknown task {name!r}; expected one of {sorted(TASKS)}")
        target, eligible = TASKS[name]
        return cls(name=name, target_column=target, eligible_column=eligible)


class ManifestTable:
    """Validated table view for a single task and split.

    Protected splits cannot be loaded unless both `allow_protected=True` and a
    non-empty `approval_token` are supplied. This makes accidental test access
    fail closed.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        task: str,
        split: str,
        *,
        allow_protected: bool = False,
        approval_token: Optional[str] = None,
        require_recorded_file_exists: bool = True,
    ) -> None:
        self.path = Path(manifest_path)
        self.task = TaskSpec.from_name(task)
        self.split = str(split)
        if self.split in PROTECTED_SPLITS and not (allow_protected and approval_token):
            raise PermissionError(
                f"Protected split {self.split!r} is locked. "
                "Professor approval and an explicit approval token are required."
            )
        frame = pd.read_csv(self.path, low_memory=False)
        missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
        if missing:
            raise ValueError(f"Manifest is missing required columns: {missing}")
        frame = frame.loc[frame["split"].astype(str).eq(self.split)].copy()
        if self.task.eligible_column:
            frame = frame.loc[frame[self.task.eligible_column].eq(1)].copy()
        if frame.empty:
            raise ValueError(f"No rows for task={self.task.name}, split={self.split}")
        if frame[self.task.target_column].isna().any():
            bad = int(frame[self.task.target_column].isna().sum())
            raise ValueError(f"{bad} eligible rows have missing target values")
        frame[self.task.target_column] = frame[self.task.target_column].astype("int8")
        observed = set(frame[self.task.target_column].unique().tolist())
        if not observed.issubset({0, 1}):
            raise ValueError(f"Non-binary target values found: {sorted(observed)}")
        if self.task.name == "stage2" and (frame["dr_grade"] == 0).any():
            raise ValueError("Stage 2 contains Grade 0 rows")
        if require_recorded_file_exists and "file_exists" in frame.columns:
            false_count = int((~frame["file_exists"].astype(bool)).sum())
            if false_count:
                raise FileNotFoundError(f"Manifest records {false_count} missing files")
        if frame["image"].duplicated().any():
            raise ValueError("Duplicate image keys exist in selected rows")
        if frame.duplicated(["patient_id", "eye"]).any():
            raise ValueError("Duplicate patient_id+eye keys exist in selected rows")
        self.frame = frame.reset_index(drop=False).rename(columns={"index": "manifest_row"})

    @property
    def target_column(self) -> str:
        return self.task.target_column

    def summary(self) -> dict:
        labels = self.frame[self.target_column]
        return {
            "manifest": str(self.path),
            "task": self.task.name,
            "split": self.split,
            "rows": int(len(self.frame)),
            "patients": int(self.frame["patient_id"].nunique()),
            "negative": int((labels == 0).sum()),
            "positive": int((labels == 1).sum()),
            "positive_rate": float(labels.mean()),
            "grade_counts": {str(k): int(v) for k, v in self.frame["dr_grade"].value_counts().sort_index().items()},
        }
