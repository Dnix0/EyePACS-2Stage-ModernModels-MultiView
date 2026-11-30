from __future__ import annotations
from pathlib import Path
import json
import platform
import sys
import time
import traceback

import torch
import timm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_mambaout_fifth_modern_prerequisites_v1"
OUT.mkdir(exist_ok=True)
OUT_JSON = OUT / "MAMBAOUT_FIFTH_MODERN_PREREQUISITE_AUDIT.json"

PRIORITY = [
    "mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k",
    "mambaout_base.in1k",
    "mambaout_small.in1k",
    "mambaout_tiny.in1k",
]


def finite_gradients(model):
    count = 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            count += 1
            if not torch.isfinite(parameter.grad).all():
                return False, count
    return count > 0, count


def main():
    report = {
        "protocol": "MAMBAOUT_FIFTH_MODERN_PREREQUISITE_AUDIT_V1",
        "decision": "FAIL",
        "role": "fifth modern supervised family candidate",
        "data_access": {
            "train": False,
            "validation": False,
            "internal": False,
            "external": False,
        },
        "selection_priority": PRIORITY,
        "checks": {},
    }

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        available = timm.list_models("*mambaout*", pretrained=True)
        report["checks"]["available_pretrained_mambaout_models"] = available

        selected = next((name for name in PRIORITY if name in available), None)
        if selected is None:
            base_models = [name for name in available if "base" in name]
            selected = base_models[0] if base_models else (available[0] if available else None)
        if selected is None:
            raise RuntimeError("No pretrained MambaOut model is registered in this timm installation")

        start_load = time.perf_counter()
        model = timm.create_model(
            selected,
            pretrained=True,
            num_classes=1,
            drop_path_rate=0.2,
        )
        load_seconds = time.perf_counter() - start_load

        data_config = timm.data.resolve_model_data_config(model)
        input_size = tuple(data_config.get("input_size", (3, 224, 224)))
        channels, height, width = input_size

        total_parameters = sum(p.numel() for p in model.parameters())
        trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

        device = torch.device("cuda")
        model = model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
        criterion = torch.nn.BCEWithLogitsLoss()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        images = torch.randn(2, channels, height, width, device=device)
        targets = torch.tensor([[0.0], [1.0]], device=device)

        torch.cuda.synchronize()
        start_smoke = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = criterion(logits.float(), targets)
        loss.backward()
        gradients_ok, gradient_count = finite_gradients(model)
        optimizer.step()
        torch.cuda.synchronize()
        smoke_seconds = time.perf_counter() - start_smoke

        report["checks"].update({
            "selected_model": selected,
            "model_class": type(model).__name__,
            "pretrained_loaded": True,
            "model_load_seconds": load_seconds,
            "python": sys.version,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "timm_version": timm.__version__,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_total_vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "torch_arch_list": torch.cuda.get_arch_list(),
            "parameter_count": total_parameters,
            "trainable_parameter_count": trainable_parameters,
            "model_data_config": {
                "input_size": list(input_size),
                "interpolation": data_config.get("interpolation"),
                "mean": list(data_config.get("mean", [])),
                "std": list(data_config.get("std", [])),
                "crop_pct": data_config.get("crop_pct"),
                "crop_mode": data_config.get("crop_mode"),
            },
            "smoke_batch_size": 2,
            "output_shape": list(logits.shape),
            "loss": float(loss.detach().cpu()),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "gradients_finite": bool(gradients_ok),
            "gradient_tensor_count": gradient_count,
            "bf16_autocast": True,
            "optimizer_step": "PASS",
            "smoke_seconds": smoke_seconds,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
        })

        blockers = []
        if list(logits.shape) != [2, 1]:
            blockers.append("unexpected_output_shape")
        if not torch.isfinite(loss):
            blockers.append("nonfinite_loss")
        if not gradients_ok:
            blockers.append("nonfinite_or_missing_gradients")

        report["blockers"] = blockers
        report["decision"] = (
            "PASS_TO_MAMBAOUT_BATCH_WORKERS_AUDIT"
            if not blockers
            else "CONDITIONAL_FIX_BLOCKERS"
        )

    except Exception as error:
        report["fatal_error"] = repr(error)
        report["traceback"] = traceback.format_exc()

    finally:
        OUT_JSON.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("OUTPUT=", OUT)


if __name__ == "__main__":
    main()
