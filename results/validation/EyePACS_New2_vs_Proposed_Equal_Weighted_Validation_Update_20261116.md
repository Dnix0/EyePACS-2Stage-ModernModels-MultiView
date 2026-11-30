# EyePACS New-2 vs Proposed Equal/Weighted Validation Update

- Date: 2026-11-16
- Scope: Validation only
- Status: IMPROVEMENT SIGNAL for Hard Cascade; NO CLEAR PAIRED IMPROVEMENT for Soft Product
- Compared rules: Equal 0.50:0.50 and prespecified MaxViT:SwinV2 0.60:0.40
- No weight grid search

## Experiment facts

- New-2: MaxViT Single-View Two-Stage + SwinV2 Single-View Two-Stage
- Proposed: MaxViT Single-View Two-Stage + SwinV2 Multi-View Two-Stage
- Stage 1 and Stage 2 probabilities were combined at model level, followed by Validation-only threshold selection.
- Input alignment: PASS, N=7,026.

## Main findings

### Equal 0.50:0.50

- Hard Cascade: New-2 F1 0.8004 -> Proposed 0.8183; Recall 0.8257 -> 0.8360; Grade 2 Recall 0.7813 -> 0.7945; patient Recall 0.8373 -> 0.8474; patient FN 129 -> 121.
- Hard paired result: image correction/harm 148/93, net +55; McNemar p=0.000479; patient correction/harm 100/62, net +38; patient-cluster bootstrap F1 difference 0.0198, 95% CI 0.00695 to 0.03261.
- Soft Product: New-2 F1 0.8174 -> Proposed 0.8281; Recall 0.7654 -> 0.8022; AUROC 0.9496 -> 0.9567; patient Recall 0.7831 -> 0.8184.
- Soft paired result: correction/harm 93/81, net +12; McNemar p=0.404; patient net 0; bootstrap F1 difference CI crosses zero.

### Fixed MaxViT:SwinV2 0.60:0.40

- Hard Cascade: New-2 F1 0.8003 -> Proposed 0.8164; Recall unchanged at 0.8353; Grade 2 Recall unchanged at 0.7936; patient Recall 0.8449 -> 0.8462; patient FN 123 -> 122.
- Hard paired result: image correction/harm 126/70, net +56; McNemar p=0.000077; patient correction/harm 91/48, net +43; bootstrap F1 difference 0.0202, 95% CI 0.00859 to 0.03231.
- Soft Product: New-2 F1 0.8216 -> Proposed 0.8283; Recall 0.7706 -> 0.8037; AUROC 0.9501 -> 0.9559; patient Recall 0.7869 -> 0.8209.
- Soft paired result: image net +2; McNemar p=0.932; patient net -6; bootstrap F1 difference CI crosses zero.

## Interpretation

- Proposed shows a reproducible Validation improvement signal in Hard Cascade under both prespecified weighting rules.
- Soft Product improves aggregate metrics, but paired evidence does not support a clear case-level improvement.
- Equal and 0.60:0.40 Proposed results are extremely close. Equal is slightly better for Hard F1, Recall, Specificity, Grade 2 Recall, and patient Recall in absolute terms, while 0.60:0.40 is only marginally better for Soft F1 and patient Recall.
- Because the weighted rule does not provide a material or consistent advantage, Equal 0.50:0.50 is the parsimonious candidate to lock for protected evaluation.
- Validation results are development-stage improvement signals, not final evidence of generalization.

## Decision needed before protected evaluation

Recommended lock: Proposed Equal 0.50:0.50, with Hard Cascade as the primary safety-oriented path and Soft Product retained as the continuous-score secondary path.

## Next work

1. Freeze Equal 0.50:0.50, Stage 1 threshold, Stage 2 threshold, Soft threshold, checkpoints, and combination equations.
2. Apply the locked configuration once to Internal test and independent holdout without retuning.
3. Audit the abnormal Messidor-2 MaxViT Direct result before the final external-evaluation table.
4. Evaluate locked New-2 and Proposed on IDRiD, Messidor-2, and APTOS.
