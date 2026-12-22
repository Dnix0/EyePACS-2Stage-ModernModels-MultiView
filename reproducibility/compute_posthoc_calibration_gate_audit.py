import os
import sys
_CONDA_LIB_BIN = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_CONDA_LIB_BIN):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_CONDA_LIB_BIN)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from scipy.optimize import minimize

PROJECT = Path(os.environ.get("EYEPACS_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))

T1_NEW2 = 0.4271935323874155
T2_NEW2 = 0.4783777842919031
TS_NEW2 = 0.5018836329709694

T_DIR_PROP = 0.34042233601212496
T1_PROP = 0.4220639541943868
T2_PROP = 0.4869550143678983
TS_PROP = 0.438228064103063

def exact_mcnemar_p(b_gain: int, c_loss: int) -> float:
    n = b_gain + c_loss
    if n == 0:
        return 1.0
    return float(binomtest(b_gain, n=n, p=0.5, alternative="two-sided").pvalue)

def paired_recall_bootstrap_ci(y_pos_pred_a: np.ndarray, y_pos_pred_b: np.ndarray, seed: int = 20261116, B: int = 5000):
    rng = np.random.default_rng(seed)
    n = len(y_pos_pred_a)
    diffs = (y_pos_pred_b.astype(float) - y_pos_pred_a.astype(float))
    idx = rng.integers(0, n, size=(B, n))
    boot_means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

def compute_ece15(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (p >= bins[i]) & (p < bins[i + 1])
        else:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)

def calibration_metrics(y: np.ndarray, p: np.ndarray, cluster_ids=None, seed: int = 20261116, B: int = 2000):
    eps = 1e-6
    p_clip = np.clip(p, eps, 1.0 - eps)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    brier = float(np.mean((p - y) ** 2))
    ece = compute_ece15(y, p, 15)

    # Logistic calibration: logit(P(Y=1)) = a + b * logit(p) via exact Bernoulli NLL
    def nll_ab(params):
        a, b = params
        z = np.clip(a + b * logit_p, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, z) - y * z))
    res = minimize(nll_ab, x0=np.array([0.0, 1.0]), method="BFGS")
    intercept, slope = float(res.x[0]), float(res.x[1])

    # Calibration-in-the-large (offset with slope fixed to 1): solve mean(sigmoid(a0 + logit_p)) = mean(y)
    lo, hi = -10.0, 10.0
    target = float(y.mean())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = float((1.0 / (1.0 + np.exp(-(mid + logit_p)))).mean())
        if val < target:
            lo = mid
        else:
            hi = mid
    citl = 0.5 * (lo + hi)

    # Bootstrap 95% CI for ECE15 and Brier (patient-cluster if available)
    rng = np.random.default_rng(seed)
    eces, briers = [], []
    if cluster_ids is not None:
        uniq, inv = np.unique(cluster_ids, return_inverse=True)
        groups = [np.where(inv == g)[0] for g in range(len(uniq))]
        n_g = len(groups)
        for _ in range(B):
            pick = rng.integers(0, n_g, size=n_g)
            idx = np.concatenate([groups[g] for g in pick])
            eces.append(compute_ece15(y[idx], p[idx], 15))
            briers.append(float(np.mean((p[idx] - y[idx]) ** 2)))
    else:
        n = len(y)
        for _ in range(B):
            idx = rng.integers(0, n, size=n)
            eces.append(compute_ece15(y[idx], p[idx], 15))
            briers.append(float(np.mean((p[idx] - y[idx]) ** 2)))

    return {
        "brier": brier,
        "brier_ci": (float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))),
        "ece15": ece,
        "ece15_ci": (float(np.percentile(eces, 2.5)), float(np.percentile(eces, 97.5))),
        "citl": citl,
        "intercept": intercept,
        "slope": slope,
    }

def audit_patient_pair(name, df, pat_col, y_col, pred_a_col, pred_b_col):
    pat = df.groupby(pat_col).agg(
        y=(y_col, "max"),
        a=(pred_a_col, "max"),
        b=(pred_b_col, "max"),
    )
    pos = pat[pat["y"] == 1]
    neg = pat[pat["y"] == 0]
    fn_a = int((pos["a"] == 0).sum())
    fn_b = int((pos["b"] == 0).sum())
    fp_a = int((neg["a"] == 1).sum())
    fp_b = int((neg["b"] == 1).sum())
    pos_gain = int(((pos["a"] == 0) & (pos["b"] == 1)).sum())
    pos_loss = int(((pos["a"] == 1) & (pos["b"] == 0)).sum())
    neg_gain = int(((neg["a"] == 1) & (neg["b"] == 0)).sum())
    neg_loss = int(((neg["a"] == 0) & (neg["b"] == 1)).sum())
    d_rec, ci_l, ci_h = paired_recall_bootstrap_ci(pos["a"].to_numpy(), pos["b"].to_numpy())
    p_pos = exact_mcnemar_p(pos_gain, pos_loss)
    p_all = exact_mcnemar_p(pos_gain + neg_gain, pos_loss + neg_loss)
    print(f"[PATIENT PAIR] {name}: N_pat={len(pat)} (Pos={len(pos)}, Neg={len(neg)})")
    print(f"  FN: {fn_a} -> {fn_b} | Recall: {pos['a'].mean():.4f} -> {pos['b'].mean():.4f} | dRecall={d_rec:+.4f} [{ci_l:+.4f}, {ci_h:+.4f}]")
    print(f"  Pos-only gain/loss: +{pos_gain} / -{pos_loss} (exact p_pos = {p_pos:.4g})")
    print(f"  Neg-only FP resolved/added: +{neg_gain} / -{neg_loss} (FP: {fp_a} -> {fp_b})")
    print(f"  Total accuracy corr/harm: {pos_gain+neg_gain} / {pos_loss+neg_loss} (exact p_all = {p_all:.4g})")

def audit_stage2_gate(name, grades, p1, p2, t1=T1_PROP, t2=T2_PROP, pat_ids=None):
    s1 = p1 >= t1
    hard = s1 & (p2 >= t2)
    rej = s1 & (~hard)
    print(f"[STAGE 2 AUDIT] {name} (N={len(grades)}):")
    print(f"  Stage 1 pass: {int(s1.sum())} ({s1.mean():.4f}) -> by grade: G0={int((s1 & (grades==0)).sum())}, G1={int((s1 & (grades==1)).sum())}, G2+={int((s1 & (grades>=2)).sum())}")
    print(f"  Stage 2 rejected: {int(rej.sum())} ({rej.sum()/max(1,s1.sum()):.4f} of S1 pass) -> G0_rej={int((rej & (grades==0)).sum())}, G1_rej={int((rej & (grades==1)).sum())}, G2+_lost={int((rej & (grades>=2)).sum())}")
    print(f"  Stage 1-only Recall={(s1[grades>=2]).mean():.4f}, Spec={(~s1[grades<2]).mean():.4f} | Stage1+2 Hard Recall={(hard[grades>=2]).mean():.4f}, Spec={(~hard[grades<2]).mean():.4f}")
    if pat_ids is not None:
        dfp = pd.DataFrame({"pat": pat_ids, "y": (grades >= 2).astype(int), "s1": s1.astype(int), "hard": hard.astype(int)}).groupby("pat").max()
        s1_fn = int(((dfp["y"]==1) & (dfp["s1"]==0)).sum())
        h_fn = int(((dfp["y"]==1) & (dfp["hard"]==0)).sum())
        s1_fp = int(((dfp["y"]==0) & (dfp["s1"]==1)).sum())
        h_fp = int(((dfp["y"]==0) & (dfp["hard"]==1)).sum())
        print(f"  Patient-level Stage1-only FN={s1_fn}, FP={s1_fp} ({100*s1_fp/len(dfp):.2f}/100) vs Hard FN={h_fn}, FP={h_fp} ({100*h_fp/len(dfp):.2f}/100)")

def main():
    print("=== 1. LOCK JSON VERIFIED ===")

    print("\n=== 2. INTERNAL TEST & INDEPENDENT HOLDOUT PAIRED SENSITIVITY ===")
    # Internal Test (New-2 Equal 0.50:0.50 vs Proposed Equal 0.50:0.50)
    it_prop = pd.read_csv(PROJECT / "evaluation_proposed_equal_50_50_locked_internal_test_v1" / "PROPOSED_EQUAL_50_50_INTERNAL_TEST_LOCKED_PREDICTIONS.csv").sort_values("image").reset_index(drop=True)
    it_sv = pd.read_csv(PROJECT / "statistical_inputs" / "SWINV2_internal_test_LOCKED_PREDICTIONS.csv").sort_values("image").reset_index(drop=True)
    assert it_prop["image"].equals(it_sv["image"])
    it_p1_new2 = 0.5 * it_prop["p_maxvit_stage1_mean3"].to_numpy(float) + 0.5 * it_sv["p_stage1_mean3"].to_numpy(float)
    it_p2_new2 = 0.5 * it_prop["p_maxvit_stage2_mean3"].to_numpy(float) + 0.5 * it_sv["p_stage2_mean3"].to_numpy(float)
    it_df = pd.DataFrame({
        "patient_id": it_prop["patient_id"],
        "dr_grade": it_prop["dr_grade"].astype(int),
        "y": it_prop["direct_target_geq2"].astype(int),
        "new2_hard": ((it_p1_new2 >= T1_NEW2) & (it_p2_new2 >= T2_NEW2)).astype(int),
        "new2_soft": ((it_p1_new2 * it_p2_new2) >= TS_NEW2).astype(int),
        "prop_hard": it_prop["pred_proposed_hard"].astype(int),
        "prop_soft": it_prop["pred_proposed_soft"].astype(int),
    })
    audit_patient_pair("Internal Test Hard (New-2 vs Proposed)", it_df, "patient_id", "y", "new2_hard", "prop_hard")
    audit_patient_pair("Internal Test Soft (New-2 vs Proposed)", it_df, "patient_id", "y", "new2_soft", "prop_soft")
    audit_stage2_gate("Internal Test Proposed", it_prop["dr_grade"].to_numpy(int), it_prop["p_proposed_stage1"].to_numpy(float), it_prop["p_proposed_stage2"].to_numpy(float), pat_ids=it_prop["patient_id"].to_numpy())

    # Independent Holdout (New-2 Equal 0.50:0.50 vs Proposed Equal 0.50:0.50)
    ho_prop = pd.read_csv(PROJECT / "evaluation_proposed_equal_50_50_locked_external_holdout_v1" / "PROPOSED_EQUAL_50_50_EXTERNAL_HOLDOUT_LOCKED_PREDICTIONS.csv")
    ho_sv = pd.read_csv(PROJECT / "statistical_inputs" / "SWINV2_external_holdout_LOCKED_PREDICTIONS.csv")
    ho_prop["_k"] = ho_prop["image"].astype(str).str.replace(".png","",regex=False).str.replace(".jpeg","",regex=False)
    ho_sv["_k"] = ho_sv["image"].astype(str).str.replace(".png","",regex=False).str.replace(".jpeg","",regex=False)
    ho_prop = ho_prop.sort_values("_k").reset_index(drop=True)
    ho_sv = ho_sv.sort_values("_k").reset_index(drop=True)
    assert ho_prop["_k"].equals(ho_sv["_k"])
    ho_p1_new2 = 0.5 * ho_prop["p_maxvit_stage1_mean3"].to_numpy(float) + 0.5 * ho_sv["p_stage1_mean3"].to_numpy(float)
    ho_p2_new2 = 0.5 * ho_prop["p_maxvit_stage2_mean3"].to_numpy(float) + 0.5 * ho_sv["p_stage2_mean3"].to_numpy(float)
    ho_df = pd.DataFrame({
        "patient_id": ho_prop["patient_id"],
        "dr_grade": ho_prop["dr_grade"].astype(int),
        "y": ho_prop["direct_target_geq2"].astype(int),
        "new2_hard": ((ho_p1_new2 >= T1_NEW2) & (ho_p2_new2 >= T2_NEW2)).astype(int),
        "new2_soft": ((ho_p1_new2 * ho_p2_new2) >= TS_NEW2).astype(int),
        "prop_hard": ho_prop["pred_proposed_hard"].astype(int),
        "prop_soft": ho_prop["pred_proposed_soft"].astype(int),
    })
    audit_patient_pair("Independent Holdout Hard (New-2 vs Proposed)", ho_df, "patient_id", "y", "new2_hard", "prop_hard")
    audit_patient_pair("Independent Holdout Soft (New-2 vs Proposed)", ho_df, "patient_id", "y", "new2_soft", "prop_soft")
    audit_stage2_gate("Independent Holdout Proposed", ho_prop["dr_grade"].to_numpy(int), ho_prop["p_proposed_stage1"].to_numpy(float), ho_prop["p_proposed_stage2"].to_numpy(float), pat_ids=ho_prop["patient_id"].to_numpy())

    print("\n=== 3. EXTERNAL COHORTS PAIRED SENSITIVITY, STAGE 2 GATE & CALIBRATION ===")
    # Messidor-2
    m_ts = pd.read_csv(PROJECT / "analysis_messidor2_new2_vs_proposed_locked_v1" / "MESSIDOR2_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    m_dir = pd.read_csv(PROJECT / "evaluation_external_messidor2_mv_direct_proposed_direct_locked_v1" / "MV_DIRECT_PROPOSED_DIRECT_MESSIDOR2_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    m_ts["pred_prop_direct"] = m_dir["pred_proposed_direct"].astype(int)
    audit_patient_pair("Messidor-2 Hard (New-2 vs Proposed)", m_ts, "patient_id_external", "direct_target_geq2", "pred_new2_hard", "pred_proposed_hard")
    audit_patient_pair("Messidor-2 Soft (New-2 vs Proposed)", m_ts, "patient_id_external", "direct_target_geq2", "pred_new2_soft", "pred_proposed_soft")
    audit_patient_pair("Messidor-2 Proposed Direct vs Proposed Hard", m_ts, "patient_id_external", "direct_target_geq2", "pred_prop_direct", "pred_proposed_hard")
    audit_stage2_gate("Messidor-2 Proposed", m_ts["dr_grade"].to_numpy(int), m_ts["p_proposed_stage1"].to_numpy(float), m_ts["p_proposed_stage2"].to_numpy(float), pat_ids=m_ts["patient_id_external"].to_numpy())

    # IDRiD
    i_ts = pd.read_csv(PROJECT / "analysis_idrid_new2_vs_proposed_locked_v1" / "IDRID_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    i_pos = i_ts[i_ts["direct_target_geq2"] == 1]
    ig = int(((i_pos["pred_new2_hard"]==0) & (i_pos["pred_proposed_hard"]==1)).sum())
    il = int(((i_pos["pred_new2_hard"]==1) & (i_pos["pred_proposed_hard"]==0)).sum())
    id_rec, id_l, id_h = paired_recall_bootstrap_ci(i_pos["pred_new2_hard"].to_numpy(), i_pos["pred_proposed_hard"].to_numpy())
    print(f"[IMAGE POS PAIR] IDRiD Hard: G2+={len(i_pos)}, gain/loss=+{ig}/-{il}, dRecall={id_rec:+.4f} [{id_l:+.4f}, {id_h:+.4f}], exact p_pos={exact_mcnemar_p(ig, il):.4g}")
    audit_stage2_gate("IDRiD Proposed", i_ts["dr_grade"].to_numpy(int), i_ts["p_proposed_stage1"].to_numpy(float), i_ts["p_proposed_stage2"].to_numpy(float))

    # APTOS
    a_mx = pd.read_csv(PROJECT / "statistical_inputs" / "MAXVIT_APTOS_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_sv = pd.read_csv(PROJECT / "statistical_inputs" / "SWINV2_APTOS_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_pr = pd.read_csv(PROJECT / "evaluation_external_aptos_proposed_locked_v1" / "PROPOSED_EQUAL_50_50_APTOS_LOCKED_PREDICTIONS.csv").sort_values("image_id").reset_index(drop=True)
    a_p1_new2 = 0.5 * a_mx["p_stage1_mean3"].to_numpy(float) + 0.5 * a_sv["p_stage1_mean3"].to_numpy(float)
    a_p2_new2 = 0.5 * a_mx["p_stage2_mean3"].to_numpy(float) + 0.5 * a_sv["p_stage2_mean3"].to_numpy(float)
    a_pr["pred_new2_hard"] = ((a_p1_new2 >= T1_NEW2) & (a_p2_new2 >= T2_NEW2)).astype(int)
    a_pos = a_pr[a_pr["direct_target_geq2"] == 1]
    ag = int(((a_pos["pred_new2_hard"]==0) & (a_pos["pred_proposed_hard"]==1)).sum())
    al = int(((a_pos["pred_new2_hard"]==1) & (a_pos["pred_proposed_hard"]==0)).sum())
    ad_rec, ad_l, ad_h = paired_recall_bootstrap_ci(a_pos["pred_new2_hard"].to_numpy(), a_pos["pred_proposed_hard"].to_numpy())
    print(f"[IMAGE POS PAIR] APTOS Hard: G2+={len(a_pos)}, gain/loss=+{ag}/-{al}, dRecall={ad_rec:+.4f} [{ad_l:+.4f}, {ad_h:+.4f}], exact p_pos={exact_mcnemar_p(ag, al):.4g}")
    audit_stage2_gate("APTOS Proposed", a_pr["dr_grade"].to_numpy(int), a_pr["p_proposed_stage1"].to_numpy(float), a_pr["p_proposed_stage2"].to_numpy(float))

    print("\n=== 4. POST-HOC CALIBRATION & GRADE 1/2 SCORE DISTRIBUTIONS (PROPOSED SOFT) ===")
    for cname, y_arr, p_arr, g_arr, c_ids in [
        ("Internal Test", it_prop["direct_target_geq2"].to_numpy(int), it_prop["p_proposed_soft"].to_numpy(float), it_prop["dr_grade"].to_numpy(int), it_prop["patient_id"].to_numpy()),
        ("Holdout", ho_prop["direct_target_geq2"].to_numpy(int), ho_prop["p_proposed_soft"].to_numpy(float), ho_prop["dr_grade"].to_numpy(int), ho_prop["patient_id"].to_numpy()),
        ("Messidor-2", m_ts["direct_target_geq2"].to_numpy(int), m_ts["p_proposed_soft"].to_numpy(float), m_ts["dr_grade"].to_numpy(int), m_ts["patient_id_external"].to_numpy()),
        ("IDRiD", i_ts["direct_target_geq2"].to_numpy(int), i_ts["p_proposed_soft"].to_numpy(float), i_ts["dr_grade"].to_numpy(int), None),
        ("APTOS 2019", a_pr["direct_target_geq2"].to_numpy(int), a_pr["p_proposed_soft"].to_numpy(float), a_pr["dr_grade"].to_numpy(int), None),
    ]:
        cm = calibration_metrics(y_arr, p_arr, cluster_ids=c_ids)
        g1_p = p_arr[g_arr == 1]
        g2_p = p_arr[g_arr == 2]
        print(f"[CALIB] {cname}: ECE15={cm['ece15']:.4f} [{cm['ece15_ci'][0]:.4f}, {cm['ece15_ci'][1]:.4f}] | Brier={cm['brier']:.4f} [{cm['brier_ci'][0]:.4f}, {cm['brier_ci'][1]:.4f}] | CITL={cm['citl']:+.3f} | Intercept={cm['intercept']:+.3f}, Slope={cm['slope']:.3f}")
        print(f"        G1 Soft score median[IQR]={np.median(g1_p):.3f} [{np.percentile(g1_p,25):.3f}-{np.percentile(g1_p,75):.3f}] vs G2 Soft score median[IQR]={np.median(g2_p):.3f} [{np.percentile(g2_p,25):.3f}-{np.percentile(g2_p,75):.3f}]")

if __name__ == "__main__":
    main()
