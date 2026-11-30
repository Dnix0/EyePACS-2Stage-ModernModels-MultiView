from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import ManifestTable


class EyePACSTaskDataset(Dataset):
    """Image dataset returning training tensors plus alignment metadata."""

    def __init__(
        self,
        table: ManifestTable,
        transform: Optional[Callable] = None,
        *,
        path_override_root: Optional[str | Path] = None,
        verify_paths: bool = False,
    ) -> None:
        self.table = table
        self.df = table.frame
        self.transform = transform
        self.path_override_root = Path(path_override_root) if path_override_root else None
        if verify_paths:
            missing = [str(self._resolve_path(row)) for _, row in self.df.iterrows() if not self._resolve_path(row).is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} files are missing; first={missing[0]}")

    def _resolve_path(self, row) -> Path:
        raw = Path(str(row["image_path"]))
        if self.path_override_root is None:
            return raw
        return self.path_override_root / raw.name

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        path = self._resolve_path(row)
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        else:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            image = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return {
            "image_tensor": image,
            "target": torch.tensor(float(row[self.table.target_column]), dtype=torch.float32),
            "manifest_row": int(row["manifest_row"]),
            "image_name": str(row["image"]),
            "image_path": str(path),
            "patient_id": str(row["patient_id"]),
            "eye": str(row["eye"]),
            "dr_grade": int(row["dr_grade"]),
            "split": str(row["split"]),
            "task": self.table.task.name,
        }
