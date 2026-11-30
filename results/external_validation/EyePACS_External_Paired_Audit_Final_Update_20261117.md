# EyePACS External Paired Audit Final Update

- Date: 2026-11-17
- Status: Three-dataset external paired audit completed
- Comparison: New-2 Single-View ensemble vs Proposed Multi-View ensemble
- External-label selection: None

## Locked configurations

### New-2
- MaxViT SV Two-Stage + SwinV2 SV Two-Stage
- Equal 0.50:0.50
- Stage 1 threshold: 0.42719353238741553
- Stage 2 threshold: 0.47837778429190314
- Soft threshold: 0.5018836329709694

### Proposed
- MaxViT SV Two-Stage + SwinV2 MV Two-Stage
- Equal 0.50:0.50
- Primary: Hard Cascade
- Secondary: Soft Product
- Stage 1 threshold: 0.4220639541745186
- Stage 2 threshold: 0.4869550143678982
- Soft threshold: 0.4382280641240555

## Messidor-2

### Hard
- New-2 F1 0.7439 -> Proposed 0.8745
- Recall 0.6039 -> 0.8993
- Grade 2 Recall 174/347 -> 302/347
- FN 181 -> 46; FP 9 -> 72
- Image correction/harm/net: 136/64/+72
- Image McNemar exact p=3.904e-7
- Patient Recall 0.6679 -> 0.9104
- Patient FN 89 -> 24; FP 6 -> 45
- Patient correction/harm/net: 66/40/+26
- Patient McNemar p=0.0148
- Patient-cluster bootstrap F1 difference 95% CI: +0.0439 to +0.1277

### Soft
- New-2 F1 0.6154 -> Proposed 0.8505
- Recall 0.4464 -> 0.7593
- AUROC 0.9531 -> 0.9751
- FN 253 -> 110; FP 2 -> 12
- Image correction/harm/net: 143/10/+133
- Image McNemar exact p=2.699e-31
- Patient Recall 0.5000 -> 0.7910
- Patient F1 0.6650 -> 0.8671
- Patient correction/harm/net: 78/8/+70
- Patient McNemar p=1.524e-15
- Patient-cluster bootstrap F1 difference 95% CI: +0.1582 to +0.2513

## IDRiD official test

### Hard
- New-2 F1 0.8696 -> Proposed 0.9023
- Recall 0.7813 -> 0.9375
- Grade 2 Recall 22/32 -> 29/32
- Correction/harm/net: 10/8/+2
- McNemar exact p=0.8145
- All corrections were Grade 2+; Grade 2+ harm was 0

### Soft
- New-2 F1 0.8364 -> Proposed 0.9048
- Recall 0.7188 -> 0.8906
- AUROC 0.9223 -> 0.9435
- Correction/harm/net: 11/5/+6
- McNemar exact p=0.2101
- All corrections were Grade 2+; Grade 2+ harm was 0

Interpretation: directionally favorable but statistically uncertain because N=103 and the negative/Grade 1 subsets are small.

## APTOS 2019

### Routing finding
- Manifest, labels, image alignment, and probability alignment passed.
- The primary external limitation is Stage 2 Grade 1/2 boundary shift, not a calculation error.
- Grade 1 Stage 2 mean probability: MaxViT SV 0.7944, SwinV2 SV 0.8709, SwinV2 MV 0.9559, Proposed 0.8751.
- SwinV2 MV amplifies the already-present positive shift.

### Hard
- Grade 2+ correction: 54; Grade 2+ harm: 0
- Grade 1 new harm: 63
- Overall correction/harm/net: 56/72/-16
- Grade 1 positive rate: New-2 78.92% -> Proposed 95.41%

### Soft
- Grade 2+ correction: 112; Grade 2+ harm: 0
- Grade 1 new harm: 107
- Overall correction/harm/net: 113/111/+2
- Grade 1 positive rate: New-2 61.89% -> Proposed 90.54%

Interpretation: strong reduction in referable-DR false negatives but substantial Grade 1 referral burden. Report as a safety-referral trade-off, not unconditional superiority.

## Grade 3/4 interpretation

Values near 1.0000 are binary Grade 2+ sensitivities, not multiclass grade accuracies. They must be reported with denominators:
- Messidor-2 Grade 3: 75/75; Grade 4: 34/35
- IDRiD Hard Grade 3: 18/19; Grade 4: 13/13
- APTOS Grade 3: 193/193; Grade 4: 294/295

## Overall decision

- Messidor-2 provides the strongest paired external evidence for Proposed.
- IDRiD shows the same safety direction but is underpowered.
- APTOS confirms Grade 2+ correction but exposes substantial Grade 1 referral harm.
- Proposed remains locked and is not retuned using external labels.
- Final superiority claims remain pending computational-cost and efficiency analysis.

## Remaining work before the professor-facing final tables

1. Receive independent computational-cost results from the second author.
2. Measure MaxViT SV, SwinV2 SV, SwinV2 MV, New-2, Proposed, and exploratory MaxViT MV seed42.
3. Separate worst-case Two-Stage cost from real-cascade cost.
4. Add parameters, MACs/FLOPs, checkpoint size, VRAM, preprocessing, GPU forward, end-to-end latency, throughput, and cache storage.
5. Complete MaxViT MV seed42 Validation-only exploratory analysis without changing Proposed.
6. Then construct the professor-requested final Dataset/Unit x Model table with Direct, Stage 1, Stage 2, Hard, and Soft columns.
7. Provide separate clinical-safety/referral and computational-cost tables.
