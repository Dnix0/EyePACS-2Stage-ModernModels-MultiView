MAXVIT DIRECT VS EXP-MSE5 PAIRED VALIDATION V1

Purpose
- Compare the locked MaxViT Direct Seed42 system with the locked MaxViT Joint exp-MSE5 Seed42 system.
- Validation only. No Internal or External access.
- No threshold, lambda, loss-weight, or checkpoint search.

Expected inputs in the project root
1) outputs_maxvit_base384_direct_s42_b8w4_v1\best_f1_validation_predictions.csv
   and best_f1_metrics.json or RUN_COMPLETE.json
2) outputs_maxvit_joint_expmse5_s42_b8w4_v1\best_f1_validation_predictions.csv
   and best_f1_metrics.json or RUN_COMPLETE.json

Run
  RUN_MAXVIT_DIRECT_VS_EXPMSE5_PAIRED_V1.bat

Outputs
  analysis_maxvit_direct_vs_expmse5_paired_v1\
  - MAXVIT_DIRECT_VS_EXPMSE5_PAIRED_VALIDATION_ANALYSIS.json
  - paired_patient_cluster_bootstrap.csv
  - aligned_direct_vs_expmse5_validation.csv
  - SUMMARY.txt

Statistics
- 5,000 patient-cluster bootstrap replicates by default.
- Override with: set BOOTSTRAP_N=10000
- Paired CIs for F1, AUROC, Recall, Specificity, FN/FP, Grade 2 Recall,
  patient F1/Recall/FN, and unilateral-positive Recall.
- Exact McNemar test and correction/harm counts.

Interpretation
- Positive delta means exp-MSE5 minus Direct, except FN/FP where negative is fewer errors.
- This analysis does not establish Grade 1 clinical usefulness. Use the separately locked 3-state analysis for that question.
