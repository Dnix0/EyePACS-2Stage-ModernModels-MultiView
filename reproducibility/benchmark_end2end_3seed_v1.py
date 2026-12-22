import os
import sys
_CONDA_LIB_BIN = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_CONDA_LIB_BIN):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_CONDA_LIB_BIN)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import time
import platform
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import timm

PROJECT = Path(os.environ.get("EYEPACS_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))
MANIFEST = PROJECT / "data" / "manifests" / "manifest_patient_splits_cached384_exact_png_2stage_v1.csv"
OUT_JSON = Path(__file__).resolve().parent / "END2END_3SEED_LATENCY_RESULTS.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

T1_NEW2 = 0.4271935323874155
T1_PROP = 0.4220639541745186


class SharedSwinV2MultiView(nn.Module):
    """Exact weight-shared SwinV2-Base 5-view equal-feature-mean model."""
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            drop_path_rate=0.2,
        )
        self.head = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x5):
        # x5: (B*5, 3, 256, 256)
        feats = self.backbone(x5)  # (B*5, 1024)
        b = feats.shape[0] // 5
        fused = feats.view(b, 5, -1).mean(dim=1)
        return self.head(fused)


def to_tensor_chw(rgb_uint8: np.ndarray) -> torch.Tensor:
    arr = (rgb_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def preprocess_ben_graham_clahe_384(rgb_native: np.ndarray) -> np.ndarray:
    """Standardized 384x384 Ben Graham (sigma=10) + LAB-L CLAHE (clipLimit=2.0, 8x8)."""
    resized = cv2.resize(rgb_native, (384, 384), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(resized, (0, 0), sigmaX=10)
    bg = cv2.addWeighted(resized, 4.0, blur, -4.0, 128)
    lab = cv2.cvtColor(bg, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def preprocess_native_5views_256(rgb_native: np.ndarray, sv_384: np.ndarray) -> torch.Tensor:
    """View 1 Global (256x256 from sv_384) + Views 2-5 native LAB-L CLAHE 0.65 corner crops (256x256)."""
    v1 = cv2.resize(sv_384, (256, 256), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(rgb_native, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    nat_clahe = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    h, w = nat_clahe.shape[:2]
    cw = max(1, int(round(w * 0.65)))
    ch = max(1, int(round(h * 0.65)))
    crops = [
        nat_clahe[0:ch, 0:cw],
        nat_clahe[0:ch, w - cw:w],
        nat_clahe[h - ch:h, 0:cw],
        nat_clahe[h - ch:h, w - cw:w],
    ]
    views = [to_tensor_chw(v1)] + [
        to_tensor_chw(cv2.resize(c, (256, 256), interpolation=cv2.INTER_CUBIC)) for c in crops
    ]
    return torch.stack(views, dim=0)  # (5, 3, 256, 256)


def summarize_ms(arr):
    a = np.asarray(arr, dtype=float)
    return {
        "mean_ms": round(float(np.mean(a)), 2),
        "sd_ms": round(float(np.std(a, ddof=1)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "throughput_img_s_at_mean": round(float(1000.0 / np.mean(a)), 2),
    }


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    df = pd.read_csv(MANIFEST)
    # Select first 120 holdout (or test) images with valid raw JPEGs (20 warmup + 100 timed)
    split_col = "split" if "split" in df.columns else [c for c in df.columns if "split" in c.lower()][0]
    sub = df[df[split_col].astype(str).str.contains("holdout|test", case=False, regex=True)].copy()
    raw_paths = [Path(p) for p in sub["original_image_path"].astype(str) if Path(p).is_file()]
    assert len(raw_paths) >= 120, f"Found only {len(raw_paths)} raw paths"
    warmup_paths = raw_paths[:20]
    bench_paths = raw_paths[20:120]
    print(f"Using 20 warmup + 100 benchmark raw native fundus JPEGs on {torch.cuda.get_device_name(0)}", flush=True)

    # -------------------------------------------------------------------------
    # Benchmark 1: New-2 Full 3-Seed Online End-to-End (12 models in VRAM)
    # -------------------------------------------------------------------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mx_s1 = [timm.create_model("maxvit_base_tf_384.in21k_ft_in1k", pretrained=False, num_classes=1).to(device).eval() for _ in range(3)]
    sv_s1 = [timm.create_model("swinv2_base_window12to16_192to256.ms_in22k_ft_in1k", pretrained=False, num_classes=1).to(device).eval() for _ in range(3)]
    mx_s2 = [timm.create_model("maxvit_base_tf_384.in21k_ft_in1k", pretrained=False, num_classes=1).to(device).eval() for _ in range(3)]
    sv_s2 = [timm.create_model("swinv2_base_window12to16_192to256.ms_in22k_ft_in1k", pretrained=False, num_classes=1).to(device).eval() for _ in range(3)]

    def run_new2_one(img_path: Path):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        t_dec = time.perf_counter()

        sv384 = preprocess_ben_graham_clahe_384(rgb)
        sv256 = cv2.resize(sv384, (256, 256), interpolation=cv2.INTER_CUBIC)
        x384 = to_tensor_chw(sv384).unsqueeze(0).to(device, non_blocking=False)
        x256 = to_tensor_chw(sv256).unsqueeze(0).to(device, non_blocking=False)
        torch.cuda.synchronize()
        t_pre = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p1_m = sum(torch.sigmoid(m(x384)) for m in mx_s1) / 3.0
            p1_s = sum(torch.sigmoid(m(x256)) for m in sv_s1) / 3.0
            _ = 0.5 * p1_m + 0.5 * p1_s
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p2_m = sum(torch.sigmoid(m(x384)) for m in mx_s2) / 3.0
            p2_s = sum(torch.sigmoid(m(x256)) for m in sv_s2) / 3.0
            _ = 0.5 * p2_m + 0.5 * p2_s
        torch.cuda.synchronize()
        t_s2 = time.perf_counter()

        return (
            (t_dec - t0) * 1000.0,
            (t_pre - t_dec) * 1000.0,
            (t_s1 - t_pre) * 1000.0,
            (t_s2 - t_s1) * 1000.0,
            (t_s2 - t0) * 1000.0,
        )

    for wp in warmup_paths:
        run_new2_one(wp)
    torch.cuda.reset_peak_memory_stats()
    n2_records = [run_new2_one(bp) for bp in bench_paths]
    n2_vram_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    n2_vram_res_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
    del sv_s1, sv_s2
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Benchmark 2: Proposed Full 3-Seed Online End-to-End (12 models in VRAM)
    # -------------------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    mv_s1 = [SharedSwinV2MultiView().to(device).eval() for _ in range(3)]
    mv_s2 = [SharedSwinV2MultiView().to(device).eval() for _ in range(3)]

    def run_prop_one(img_path: Path):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        t_dec = time.perf_counter()

        sv384 = preprocess_ben_graham_clahe_384(rgb)
        x384 = to_tensor_chw(sv384).unsqueeze(0).to(device, non_blocking=False)
        x5_256 = preprocess_native_5views_256(rgb, sv384).to(device, non_blocking=False)  # (5, 3, 256, 256)
        torch.cuda.synchronize()
        t_pre = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p1_m = sum(torch.sigmoid(m(x384)) for m in mx_s1) / 3.0
            p1_v = sum(torch.sigmoid(m(x5_256)) for m in mv_s1) / 3.0
            _ = 0.5 * p1_m + 0.5 * p1_v
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p2_m = sum(torch.sigmoid(m(x384)) for m in mx_s2) / 3.0
            p2_v = sum(torch.sigmoid(m(x5_256)) for m in mv_s2) / 3.0
            _ = 0.5 * p2_m + 0.5 * p2_v
        torch.cuda.synchronize()
        t_s2 = time.perf_counter()

        return (
            (t_dec - t0) * 1000.0,
            (t_pre - t_dec) * 1000.0,
            (t_s1 - t_pre) * 1000.0,
            (t_s2 - t_s1) * 1000.0,
            (t_s2 - t0) * 1000.0,
        )

    for wp in warmup_paths:
        run_prop_one(wp)
    torch.cuda.reset_peak_memory_stats()
    pr_records = [run_prop_one(bp) for bp in bench_paths]
    pr_vram_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    pr_vram_res_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)

    n2_arr = np.asarray(n2_records, float)  # cols: dec, pre, s1, s2, total_worst
    pr_arr = np.asarray(pr_records, float)

    # Routed end-to-end simulation using exact empirical Stage 1 pass rates on Holdout & External cohorts
    # For each of the 100 real image timings, routed latency = dec + pre + s1 + I(pass)*s2.
    # We compute both exact expected routed distribution using deterministic Bernoulli indicator matching cohort pass_rate
    # AND Stage-1-exit-only vs Stage-1+2-full distributions!
    pass_rates = {
        "EyePACS_Holdout": 0.2368,
        "Messidor2": 0.2907,
        "IDRiD": 0.6699,
        "APTOS2019": 0.5093,
    }
    rng = np.random.default_rng(20261214)
    routed_prop = {}
    for cname, prate in pass_rates.items():
        # Expected analytical mean + 1,000-draw Monte Carlo over the 100 empirical per-image component vectors for p50/p95
        base_s1_e2e = pr_arr[:, 0] + pr_arr[:, 1] + pr_arr[:, 2]
        s2_vec = pr_arr[:, 3]
        samples = []
        for _ in range(50):
            mask = (rng.random(len(base_s1_e2e)) < prate).astype(float)
            samples.append(base_s1_e2e + mask * s2_vec)
        cat = np.concatenate(samples)
        routed_prop[cname] = {
            "pass_rate": prate,
            "analytical_mean_ms": round(float(np.mean(base_s1_e2e) + prate * np.mean(s2_vec)), 2),
            "p50_ms": round(float(np.percentile(cat, 50)), 2),
            "p95_ms": round(float(np.percentile(cat, 95)), 2),
            "throughput_img_s": round(float(1000.0 / (np.mean(base_s1_e2e) + prate * np.mean(s2_vec))), 2),
        }

    results = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "cpu": platform.processor(),
            "pytorch": torch.__version__,
            "timm": timm.__version__,
            "python": platform.python_version(),
            "precision": "BF16 mixed precision (12 checkpoints resident online for full 3-seed 2-stage ensemble)",
            "warmup_images": 20,
            "timed_images": 100,
            "batch_size": 1,
        },
        "new2_3seed_end2end_batch1": {
            "peak_allocated_vram_mib": n2_vram_alloc_mib,
            "peak_reserved_vram_mib": n2_vram_res_mib,
            "decode_rgb": summarize_ms(n2_arr[:, 0]),
            "cpu_preprocess_h2d": summarize_ms(n2_arr[:, 1]),
            "gpu_3seed_stage1": summarize_ms(n2_arr[:, 2]),
            "gpu_3seed_stage2": summarize_ms(n2_arr[:, 3]),
            "stage1_early_exit_total": summarize_ms(n2_arr[:, 0] + n2_arr[:, 1] + n2_arr[:, 2]),
            "worst_case_both_stages_total": summarize_ms(n2_arr[:, 4]),
        },
        "proposed_3seed_end2end_batch1": {
            "peak_allocated_vram_mib": pr_vram_alloc_mib,
            "peak_reserved_vram_mib": pr_vram_res_mib,
            "decode_rgb": summarize_ms(pr_arr[:, 0]),
            "cpu_preprocess_5view_h2d": summarize_ms(pr_arr[:, 1]),
            "gpu_3seed_stage1": summarize_ms(pr_arr[:, 2]),
            "gpu_3seed_stage2": summarize_ms(pr_arr[:, 3]),
            "stage1_early_exit_total": summarize_ms(pr_arr[:, 0] + pr_arr[:, 1] + pr_arr[:, 2]),
            "worst_case_both_stages_total": summarize_ms(pr_arr[:, 4]),
            "hard_cascade_routed_by_cohort": routed_prop,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
