from pathlib import Path
import json

ROOT = Path(r"C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView")
RUN_ROOT = ROOT / "outputs_legacy3_seed42_bce_v1"
models = ["resnet50", "efficientnet_b3"]
lines = ["@echo off", "setlocal", f'cd /d {ROOT}']
for model in models:
    run_dir = RUN_ROOT / f"{model}_stage2_S42"
    metrics = json.loads((run_dir / "best_f1_metrics.json").read_text(encoding="utf-8"))
    threshold = float(metrics["threshold"])
    output_dir = ROOT / f"exports_{model}_cascade_v1"
    command = (
        f'python infer_legacy_stage2_full_validation.py --model {model} '
        f'--checkpoint "{run_dir / "best_f1.pth"}" --threshold {threshold:.12g} '
        f'--batch-size 4 --workers 8 --output-dir "{output_dir}"'
    )
    lines += ["echo ============================================================", f"echo Full-validation Stage 2 inference: {model}, threshold={threshold:.12g}", command, "if errorlevel 1 exit /b 1"]
lines += ["echo Full-validation inference completed for ResNet50 and EfficientNetB3.", "endlocal"]
out = ROOT / "RUN_REMAINING_LEGACY_STAGE2_FULL_VALIDATION.bat"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out)
