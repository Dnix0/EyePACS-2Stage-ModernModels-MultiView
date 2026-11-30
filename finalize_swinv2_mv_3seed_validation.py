from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent

FILES = {
    42: ROOT
    / "outputs_swinv2_mv_equalmean_twostage_s42_validation_analysis_v1"
    / "MV_EQUALMEAN_FULLVAL_ALIGNED_PREDICTIONS.csv",

    1234: ROOT
    / "outputs_swinv2_mv_equalmean_twostage_s1234_validation_analysis_v1"
    / "MV_EQUALMEAN_FULLVAL_ALIGNED_PREDICTIONS.csv",

    2025: ROOT
    / "outputs_swinv2_mv_equalmean_twostage_s2025_validation_analysis_v1"
    / "MV_EQUALMEAN_FULLVAL_ALIGNED_PREDICTIONS.csv",
}

OUT = ROOT / "outputs_swinv2_mv_equalmean_twostage_3seed_validation_final"
OUT.mkdir(exist_ok=True)

# 이전 독립 3-seed mean-probability 분석에서 잠긴 threshold
STAGE1_THRESHOLD = 0.3336713338891664
STAGE2_THRESHOLD = 0.4522575040658315

META = [
    "image",
    "patient_id",
    "eye",
    "dr_grade",
    "direct_target_geq2",
    "stage1_target_geq1",
    "stage2_eligible",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exact_f1_threshold(y, probability):
    order = np.argsort(-probability, kind="mergesort")
    ys = y[order]
    ps = probability[order]

    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    positives = int((y == 1).sum())

    cut = np.r_[
        np.where(ps[:-1] != ps[1:])[0],
        len(ps) - 1,
    ]

    tp = tp[cut]
    fp = fp[cut]
    fn = positives - tp
    thresholds = ps[cut]

    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp, dtype=float),
        where=(2 * tp + fp + fn) > 0,
    )

    recall = np.divide(
        tp,
        positives,
        out=np.zeros_like(tp, dtype=float),
        where=positives > 0,
    )

    # 우선순위: 높은 F1 -> 높은 Recall -> 낮은 threshold
    index = np.lexsort((thresholds, -recall, -f1))[0]
    return float(thresholds[index])


def calculate(y, prediction, probability=None, threshold=None):
    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    result = {
        "threshold": threshold,
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(
            precision_score(y, prediction, zero_division=0)
        ),
        "recall": float(
            recall_score(y, prediction, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)),
        "f1": float(
            f1_score(y, prediction, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if probability is not None:
        result["auroc"] = float(roc_auc_score(y, probability))
        result["brier"] = float(
            brier_score_loss(y, probability)
        )
        result["nll"] = float(
            log_loss(
                y,
                np.clip(probability, 1e-7, 1 - 1e-7),
            )
        )
    else:
        result["auroc"] = None
        result["brier"] = None
        result["nll"] = None

    return result


frames = {}

for seed, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if len(frame) != 7026:
        raise RuntimeError(
            f"Seed {seed}: expected 7026 rows, got {len(frame)}"
        )

    if frame["image"].duplicated().any():
        raise RuntimeError(
            f"Seed {seed}: duplicate image values"
        )

    required = set(
        META + ["p_stage1", "p_stage2_fullval"]
    )

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Seed {seed}: missing columns {sorted(missing)}"
        )

    frames[seed] = (
        frame.sort_values("image")
        .reset_index(drop=True)
    )


base = frames[42]

alignment = {}

for seed in [1234, 2025]:
    current = frames[seed]

    checks = {
        column: bool(base[column].equals(current[column]))
        for column in META
    }

    alignment[f"seed42_vs_seed{seed}"] = checks

    if not all(checks.values()):
        raise RuntimeError(
            f"Alignment failure seed42 vs seed{seed}: {checks}"
        )


result = base[META].copy()

for seed in [42, 1234, 2025]:
    result[f"p_stage1_seed{seed}"] = (
        frames[seed]["p_stage1"].to_numpy()
    )
    result[f"p_stage2_fullval_seed{seed}"] = (
        frames[seed]["p_stage2_fullval"].to_numpy()
    )


result["p_stage1_mean_3seed"] = result[
    [
        "p_stage1_seed42",
        "p_stage1_seed1234",
        "p_stage1_seed2025",
    ]
].mean(axis=1)

result["p_stage2_fullval_mean_3seed"] = result[
    [
        "p_stage2_fullval_seed42",
        "p_stage2_fullval_seed1234",
        "p_stage2_fullval_seed2025",
    ]
].mean(axis=1)


result["pred_stage1_mean_3seed"] = (
    result["p_stage1_mean_3seed"] >= STAGE1_THRESHOLD
).astype(int)

result["pred_stage2_mean_3seed"] = (
    result["p_stage2_fullval_mean_3seed"]
    >= STAGE2_THRESHOLD
).astype(int)


result["pred_hard_3seed"] = (
    result["pred_stage1_mean_3seed"]
    * result["pred_stage2_mean_3seed"]
).astype(int)


result["p_soft_product_3seed"] = (
    result["p_stage1_mean_3seed"]
    * result["p_stage2_fullval_mean_3seed"]
)


y = result["direct_target_geq2"].astype(int).to_numpy()

soft_probability = (
    result["p_soft_product_3seed"].to_numpy()
)

soft_threshold = exact_f1_threshold(
    y,
    soft_probability,
)

result["pred_soft_3seed"] = (
    soft_probability >= soft_threshold
).astype(int)


hard_metrics = calculate(
    y,
    result["pred_hard_3seed"].to_numpy(),
)

soft_metrics = calculate(
    y,
    result["pred_soft_3seed"].to_numpy(),
    soft_probability,
    soft_threshold,
)


grades = result["dr_grade"].to_numpy()
patients = result["patient_id"].astype(str).to_numpy()


for name, prediction in [
    ("hard", result["pred_hard_3seed"].to_numpy()),
    ("soft", result["pred_soft_3seed"].to_numpy()),
]:
    metric = hard_metrics if name == "hard" else soft_metrics

    grade2 = grades == 2
    grade3 = grades == 3
    grade4 = grades == 4

    metric["grade2_recall"] = float(
        prediction[grade2].mean()
    )
    metric["grade3_recall"] = float(
        prediction[grade3].mean()
    )
    metric["grade4_recall"] = float(
        prediction[grade4].mean()
    )

    patient = pd.DataFrame(
        {
            "patient_id": patients,
            "y": y,
            "prediction": prediction,
        }
    ).groupby("patient_id", as_index=False).agg(
        y=("y", "max"),
        prediction=("prediction", "max"),
    )

    positive = patient["y"] == 1

    metric["patient_n"] = int(len(patient))
    metric["patient_recall"] = float(
        patient.loc[positive, "prediction"].mean()
    )
    metric["patient_fn"] = int(
        (
            patient.loc[positive, "prediction"] == 0
        ).sum()
    )


referable = y == 1
stage1_drop = (
    referable
    & (result["pred_stage1_mean_3seed"].to_numpy() == 0)
)

stage2_fn_after_pass = (
    referable
    & (result["pred_stage1_mean_3seed"].to_numpy() == 1)
    & (result["pred_stage2_mean_3seed"].to_numpy() == 0)
)


error_propagation = {
    "referable_total": int(referable.sum()),
    "stage1_dropped_referable": int(stage1_drop.sum()),
    "stage1_dropped_grade2": int(
        (
            stage1_drop
            & (grades == 2)
        ).sum()
    ),
    "stage2_fn_after_stage1_pass": int(
        stage2_fn_after_pass.sum()
    ),
}


audit = {
    "decision": "PASS",
    "n": int(len(result)),
    "seeds": [42, 1234, 2025],
    "stage1_threshold": STAGE1_THRESHOLD,
    "stage2_threshold": STAGE2_THRESHOLD,
    "soft_threshold": soft_threshold,
    "ensemble": {
        "stage1": "equal mean of three seed probabilities",
        "stage2": "equal mean of three seed probabilities",
        "hard": "thresholded mean Stage 1 AND thresholded mean Stage 2",
        "soft": "mean Stage 1 probability multiplied by mean Stage 2 probability",
    },
    "alignment": alignment,
    "input_sha256": {
        str(seed): sha256(path)
        for seed, path in FILES.items()
    },
    "internal_access": False,
    "external_access": False,
}


summary = {
    "audit": audit,
    "hard_cascade": hard_metrics,
    "soft_product": soft_metrics,
    "error_propagation": error_propagation,
}


result.to_csv(
    OUT / "SWINV2_MV_3SEED_FULLVAL_ALIGNED_PREDICTIONS.csv",
    index=False,
    float_format="%.17g",
)

pd.DataFrame(
    [
        {"method": "Hard Cascade", **hard_metrics},
        {"method": "Soft Product", **soft_metrics},
    ]
).to_csv(
    OUT / "SWINV2_MV_3SEED_VALIDATION_METRICS.csv",
    index=False,
)

with open(
    OUT / "SWINV2_MV_3SEED_VALIDATION_SUMMARY.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=2,
    )


print(json.dumps(summary, ensure_ascii=False, indent=2))

print(
    pd.DataFrame(
        [
            {"method": "Hard Cascade", **hard_metrics},
            {"method": "Soft Product", **soft_metrics},
        ]
    )[
        [
            "method",
            "f1",
            "recall",
            "specificity",
            "auroc",
            "grade2_recall",
            "patient_recall",
            "patient_fn",
        ]
    ].to_string(index=False)
)