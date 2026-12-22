import os
import sys
_CONDA_LIB_BIN = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_CONDA_LIB_BIN):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_CONDA_LIB_BIN)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(os.environ.get("EYEPACS_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))
OUT_DIR = Path(__file__).resolve().parent / "paper_figures_v1" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = Path(__file__).resolve().parent / "NET_BENEFIT_DCA_AUDIT.json"

T1_NEW2 = 0.4271935323874155
T2_NEW2 = 0.4783777842919031
TS_NEW2 = 0.5018836329709694

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.9,
})


def net_benefit_binary(y: np.ndarray, pred: np.ndarray, pt: float) -> float:
    n = float(len(y))
    tp = float(((y == 1) & (pred == 1)).sum())
    fp = float(((y == 0) & (pred == 1)).sum())
    w = pt / (1.0 - pt)
    return (tp / n) - (fp / n) * w


def reliability_points(y: np.ndarray, p: np.ndarray, n_bins: int = 8):
    # Quantile-merged or equal-width bins with >= 5 samples per bin for stable plotting
    if len(y) < 150:
        edges = np.quantile(p, np.linspace(0.0, 1.0, 6))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    for i in range(len(edges) - 1):
        if i < len(edges) - 2:
            m = (p >= edges[i]) & (p < edges[i + 1])
        else:
            m = (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum() >= 3:
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
    return np.array(xs), np.array(ys)


def main():
    # 1) EyePACS Independent Holdout (image-level for calibration, patient-level for primary clinical DCA!)
    ho_prop = pd.read_csv(PROJECT / "evaluation_proposed_equal_50_50_locked_external_holdout_v1" / "PROPOSED_EQUAL_50_50_EXTERNAL_HOLDOUT_LOCKED_PREDICTIONS.csv")
    ho_sv = pd.read_csv(PROJECT / "statistical_inputs" / "SWINV2_external_holdout_LOCKED_PREDICTIONS.csv")
    ho_mx = pd.read_csv(PROJECT / "statistical_inputs" / "MAXVIT_external_holdout_LOCKED_PREDICTIONS.csv")
    for d in (ho_prop, ho_sv, ho_mx):
        d["_k"] = d["image"].astype(str).str.replace(".png", "", regex=False).str.replace(".jpeg", "", regex=False)
    ho_prop = ho_prop.sort_values("_k").reset_index(drop=True)
    ho_sv = ho_sv.sort_values("_k").reset_index(drop=True)
    ho_mx = ho_mx.sort_values("_k").reset_index(drop=True)
    assert ho_prop["_k"].equals(ho_sv["_k"]) and ho_prop["_k"].equals(ho_mx["_k"])

    ho_p1_n2 = 0.5 * ho_prop["p_maxvit_stage1_mean3"].to_numpy(float) + 0.5 * ho_sv["p_stage1_mean3"].to_numpy(float)
    ho_p2_n2 = 0.5 * ho_prop["p_maxvit_stage2_mean3"].to_numpy(float) + 0.5 * ho_sv["p_stage2_mean3"].to_numpy(float)
    ho_prop["p_new2_soft"] = ho_p1_n2 * ho_p2_n2
    ho_prop["pred_new2_hard"] = ((ho_p1_n2 >= T1_NEW2) & (ho_p2_n2 >= T2_NEW2)).astype(int)
    ho_pat = ho_prop.groupby("patient_id").agg(
        y=("direct_target_geq2", "max"),
        p_new2_soft=("p_new2_soft", "max"),
        pred_new2_hard=("pred_new2_hard", "max"),
        p_prop_soft=("p_proposed_soft", "max"),
        pred_prop_soft=("pred_proposed_soft", "max"),
        pred_prop_hard=("pred_proposed_hard", "max"),
    )

    # 2) Messidor-2
    m_ts = pd.read_csv(PROJECT / "analysis_messidor2_new2_vs_proposed_locked_v1" / "MESSIDOR2_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    m_dir = pd.read_csv(PROJECT / "evaluation_external_messidor2_mv_direct_proposed_direct_locked_v1" / "MV_DIRECT_PROPOSED_DIRECT_MESSIDOR2_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    m_ts["p_prop_direct"] = m_dir["p_proposed_direct"].to_numpy(float)
    m_ts["pred_prop_direct"] = m_dir["pred_proposed_direct"].astype(int)
    m_pat = m_ts.groupby("patient_id_external").agg(
        y=("direct_target_geq2", "max"),
        p_new2_soft=("p_new2_soft", "max"),
        pred_new2_hard=("pred_new2_hard", "max"),
        p_prop_direct=("p_prop_direct", "max"),
        pred_prop_direct=("pred_prop_direct", "max"),
        p_prop_soft=("p_proposed_soft", "max"),
        pred_prop_soft=("pred_proposed_soft", "max"),
        pred_prop_hard=("pred_proposed_hard", "max"),
    )

    # 3) IDRiD
    i_ts = pd.read_csv(PROJECT / "analysis_idrid_new2_vs_proposed_locked_v1" / "IDRID_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    i_dir = pd.read_csv(PROJECT / "evaluation_external_idrid_mv_direct_proposed_direct_locked_v1" / "MV_DIRECT_PROPOSED_DIRECT_IDRID_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    i_ts["p_prop_direct"] = i_dir["p_proposed_direct"].to_numpy(float)
    i_ts["pred_prop_direct"] = i_dir["pred_proposed_direct"].astype(int)

    # 4) APTOS 2019
    a_mx = pd.read_csv(PROJECT / "statistical_inputs" / "MAXVIT_APTOS_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_sv = pd.read_csv(PROJECT / "statistical_inputs" / "SWINV2_APTOS_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_pr = pd.read_csv(PROJECT / "evaluation_external_aptos_proposed_locked_v1" / "PROPOSED_EQUAL_50_50_APTOS_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_dir = pd.read_csv(PROJECT / "evaluation_external_aptos_mv_direct_proposed_direct_locked_v1" / "MV_DIRECT_PROPOSED_DIRECT_APTOS_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_p1_n2 = 0.5 * a_mx["p_stage1_mean3"].to_numpy(float) + 0.5 * a_sv["p_stage1_mean3"].to_numpy(float)
    a_p2_n2 = 0.5 * a_mx["p_stage2_mean3"].to_numpy(float) + 0.5 * a_sv["p_stage2_mean3"].to_numpy(float)
    a_pr["p_new2_soft"] = a_p1_n2 * a_p2_n2
    a_pr["pred_new2_hard"] = ((a_p1_n2 >= T1_NEW2) & (a_p2_n2 >= T2_NEW2)).astype(int)
    a_pr["p_prop_direct"] = a_dir["p_proposed_direct"].to_numpy(float)
    a_pr["pred_prop_direct"] = a_dir["pred_proposed_direct"].astype(int)

    cohorts = [
        {
            "key": "EyePACS_Holdout",
            "cal_title": "(a) EyePACS Holdout (N = 3,514 imgs)",
            "dca_title": "(e) EyePACS Holdout DCA\n(1,757 pts; Prev = 22.6%)",
            "cal_y": ho_prop["direct_target_geq2"].to_numpy(int),
            "cal_n2": ho_prop["p_new2_soft"].to_numpy(float),
            "cal_pr": ho_prop["p_proposed_soft"].to_numpy(float),
            "cal_note": "ECE15: 0.017 | Brier: 0.047\nCITL: −0.157 (Slope: 1.13)",
            "dca_y": ho_pat["y"].to_numpy(int),
            "dca_n2_hard": ho_pat["pred_new2_hard"].to_numpy(int),
            "dca_pr_hard": ho_pat["pred_prop_hard"].to_numpy(int),
            "dca_pr_soft_p": ho_pat["p_prop_soft"].to_numpy(float),
            "dca_pr_dir_pred": None,
        },
        {
            "key": "Messidor2",
            "cal_title": "(b) Messidor-2 (N = 1,744 imgs)",
            "dca_title": "(f) Messidor-2 Patient DCA\n(874 pts; Prev = 30.7%)",
            "cal_y": m_ts["direct_target_geq2"].to_numpy(int),
            "cal_n2": m_ts["p_new2_soft"].to_numpy(float),
            "cal_pr": m_ts["p_proposed_soft"].to_numpy(float),
            "cal_note": "ECE15: 0.072 | Brier: 0.060\nCITL: +0.383 (Slope: 1.91)",
            "dca_y": m_pat["y"].to_numpy(int),
            "dca_n2_hard": m_pat["pred_new2_hard"].to_numpy(int),
            "dca_pr_hard": m_pat["pred_prop_hard"].to_numpy(int),
            "dca_pr_soft_p": m_pat["p_prop_soft"].to_numpy(float),
            "dca_pr_dir_pred": m_pat["pred_prop_direct"].to_numpy(int),
        },
        {
            "key": "IDRiD",
            "cal_title": "(c) IDRiD Official Test (N = 103 imgs)",
            "dca_title": "(g) IDRiD Official Test DCA\n(103 imgs; Prev = 62.1%)",
            "cal_y": i_ts["direct_target_geq2"].to_numpy(int),
            "cal_n2": i_ts["p_new2_soft"].to_numpy(float),
            "cal_pr": i_ts["p_proposed_soft"].to_numpy(float),
            "cal_note": "ECE15: 0.119 | Brier: 0.098\nCITL: +0.617 (Slope: 1.28)",
            "dca_y": i_ts["direct_target_geq2"].to_numpy(int),
            "dca_n2_hard": i_ts["pred_new2_hard"].to_numpy(int),
            "dca_pr_hard": i_ts["pred_proposed_hard"].to_numpy(int),
            "dca_pr_soft_p": i_ts["p_proposed_soft"].to_numpy(float),
            "dca_pr_dir_pred": i_ts["pred_prop_direct"].to_numpy(int),
        },
        {
            "key": "APTOS2019",
            "cal_title": "(d) APTOS 2019 (N = 3,662 imgs)",
            "dca_title": "(h) APTOS 2019 Image DCA\n(3,662 imgs; Prev = 40.6%)",
            "cal_y": a_pr["direct_target_geq2"].to_numpy(int),
            "cal_n2": a_pr["p_new2_soft"].to_numpy(float),
            "cal_pr": a_pr["p_proposed_soft"].to_numpy(float),
            "cal_note": "ECE15: 0.045 | Brier: 0.074\nCITL: −0.640 (G1 med: 0.807)",
            "dca_y": a_pr["direct_target_geq2"].to_numpy(int),
            "dca_n2_hard": a_pr["pred_new2_hard"].to_numpy(int),
            "dca_pr_hard": a_pr["pred_proposed_hard"].to_numpy(int),
            "dca_pr_soft_p": a_pr["p_proposed_soft"].to_numpy(float),
            "dca_pr_dir_pred": a_pr["pred_prop_direct"].to_numpy(int),
        },
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.1))
    plt.subplots_adjust(hspace=0.45, wspace=0.28)

    pts_grid = np.linspace(0.05, 0.50, 91)
    audit_summary = {}

    for col, c in enumerate(cohorts):
        # Top row: Reliability Diagram
        ax_c = axes[0, col]
        ax_c.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1.1, label="Ideal calibration")
        x_n2, y_n2 = reliability_points(c["cal_y"], c["cal_n2"])
        x_pr, y_pr = reliability_points(c["cal_y"], c["cal_pr"])
        ax_c.plot(x_n2, y_n2, marker="o", markersize=4.5, linestyle="--", linewidth=1.6, color="#4E79A7", label="New-2 Soft")
        ax_c.plot(x_pr, y_pr, marker="s", markersize=4.8, linestyle="-", linewidth=1.9, color="#17365D", label="Proposed Soft")
        ax_c.set_title(c["cal_title"], fontsize=9.8, fontweight="bold", color="#17365D", pad=6)
        ax_c.set_xlim(-0.02, 1.02)
        ax_c.set_ylim(-0.02, 1.02)
        ax_c.set_xlabel("Mean Predicted Referable Score", fontsize=8.8)
        if col == 0:
            ax_c.set_ylabel("Observed Referable DR Fraction", fontsize=9.0)
        ax_c.grid(True, linestyle=":", alpha=0.45)
        if col in (1, 2):
            bx, by, bva, bha = 0.96, 0.06, "bottom", "right"
        else:
            bx, by, bva, bha = 0.04, 0.94, "top", "left"
        ax_c.text(
            bx, by, c["cal_note"], transform=ax_c.transAxes, va=bva, ha=bha,
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F7FA", edgecolor="#B7C9D6", lw=0.8, alpha=0.95)
        )
        if col == 0:
            ax_c.legend(loc="lower right", fontsize=7.6, frameon=True)

        # Bottom row: Decision Curve Analysis (Net Benefit across pt = 0.05..0.50)
        ax_d = axes[1, col]
        yd = c["dca_y"]
        prev = float(yd.mean())
        nb_all = [prev - (1.0 - prev) * (pt / (1.0 - pt)) for pt in pts_grid]
        nb_n2_h = [net_benefit_binary(yd, c["dca_n2_hard"], pt) for pt in pts_grid]
        nb_pr_h = [net_benefit_binary(yd, c["dca_pr_hard"], pt) for pt in pts_grid]
        nb_pr_s = [net_benefit_binary(yd, (c["dca_pr_soft_p"] >= pt).astype(int), pt) for pt in pts_grid]

        ax_d.axhline(0.0, color="#888888", linestyle=":", linewidth=1.1, label="Refer None")
        ax_d.plot(pts_grid, nb_all, color="#AAAAAA", linestyle="-.", linewidth=1.3, label="Refer All")
        ax_d.plot(pts_grid, nb_n2_h, color="#4E79A7", linestyle="--", linewidth=1.7, label="New-2 Hard (locked)")
        if c["dca_pr_dir_pred"] is not None:
            nb_dir = [net_benefit_binary(yd, c["dca_pr_dir_pred"], pt) for pt in pts_grid]
            ax_d.plot(pts_grid, nb_dir, color="#1B9E77", linestyle="-.", linewidth=1.7, label="Proposed Direct (locked)")
        ax_d.plot(pts_grid, nb_pr_s, color="#17365D", linestyle="-", linewidth=1.5, alpha=0.85, label="Proposed Soft (pt-thresholded)")
        ax_d.plot(pts_grid, nb_pr_h, color="#D95F02", linestyle="-", linewidth=2.1, label="Proposed Hard (Primary locked)")

        ax_d.set_title(c["dca_title"], fontsize=9.5, fontweight="bold", color="#17365D", pad=6)
        ax_d.set_xlim(0.05, 0.50)
        y_top = max(prev + 0.05, max(nb_pr_h) + 0.04)
        ax_d.set_ylim(-0.05, min(0.68, y_top))
        ax_d.set_xlabel("Threshold Probability p_t (FP:FN Cost Exchange)", fontsize=8.6)
        if col == 0:
            ax_d.set_ylabel("Net Benefit (Referable Cases / Unit)", fontsize=9.0)
        ax_d.grid(True, linestyle=":", alpha=0.45)
        if col == 1:
            ax_d.legend(loc="lower left", fontsize=7.1, frameon=True)

        # Store numerical Net Benefit table at pt = 0.10 (9:1), 0.20 (4:1), 0.30 (2.33:1)
        row_nb = {}
        for pt_eval in (0.10, 0.20, 0.30):
            entry = {
                "refer_all": round(prev - (1.0 - prev) * (pt_eval / (1.0 - pt_eval)), 4),
                "new2_hard_locked": round(net_benefit_binary(yd, c["dca_n2_hard"], pt_eval), 4),
                "proposed_hard_locked": round(net_benefit_binary(yd, c["dca_pr_hard"], pt_eval), 4),
                "proposed_soft_at_pt": round(net_benefit_binary(yd, (c["dca_pr_soft_p"] >= pt_eval).astype(int), pt_eval), 4),
            }
            if c["dca_pr_dir_pred"] is not None:
                entry["proposed_direct_locked"] = round(net_benefit_binary(yd, c["dca_pr_dir_pred"], pt_eval), 4)
            row_nb[f"pt_{pt_eval:.2f}"] = entry
        audit_summary[c["key"]] = row_nb

    stem = OUT_DIR / "Supplementary_Figure_S1_Calibration_DecisionCurves"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    OUT_JSON.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print(json.dumps(audit_summary, indent=2))
    print("Saved Supplementary Figure S1 to:", stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
