from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed, seed_worker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["resnet50", "efficientnet_b3"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv"))
    parser.add_argument("--path-root", default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    set_global_seed(args.seed)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the Direct validation view so Stage 2 is inferred on all 7,026 images.
    table = ManifestTable(args.manifest, "direct", "val")
    _, transform = build_transforms(384)
    dataset = EyePACSTaskDataset(table, transform, path_override_root=args.path_root, verify_paths=False)
    generator = torch.Generator().manual_seed(args.seed + 200000)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, pretrained=False).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image_tensor"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(images).view(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= args.threshold).astype(np.int8)
            for i in range(len(probs)):
                rows.append({
                    "model": args.model,
                    "task": "stage2_full_validation_inference",
                    "manifest_row": int(batch["manifest_row"][i]),
                    "image_name": str(batch["image_name"][i]),
                    "image_path": str(batch["image_path"][i]),
                    "patient_id": str(batch["patient_id"][i]),
                    "eye": str(batch["eye"][i]),
                    "dr_grade": int(batch["dr_grade"][i]),
                    "direct_target_geq2": int(batch["target"][i].item()),
                    "stage2_prob": float(probs[i]),
                    "stage2_pred": int(preds[i]),
                    "stage2_threshold": float(args.threshold),
                })

    df = pd.DataFrame(rows)
    if len(df) != 7026:
        raise ValueError(f"Expected 7026 rows, got {len(df)}")
    if df["manifest_row"].duplicated().any():
        raise ValueError("Duplicate manifest_row values")
    stem = args.model.upper().replace("EFFICIENTNET_B3", "EFFB3")
    csv_path = output_dir / f"{stem}_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    audit = {
        "decision": "PASS",
        "model": args.model,
        "rows": int(len(df)),
        "grade_counts": {str(k): int(v) for k, v in df.dr_grade.value_counts().sort_index().items()},
        "grade0_rows": int((df.dr_grade == 0).sum()),
        "stage1_filter_used": False,
        "ground_truth_filter_used": False,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "threshold": float(args.threshold),
        "output_csv": str(csv_path),
    }
    audit_path = output_dir / f"{stem}_STAGE2_FULL_VALIDATION_INFERENCE_AUDIT.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
