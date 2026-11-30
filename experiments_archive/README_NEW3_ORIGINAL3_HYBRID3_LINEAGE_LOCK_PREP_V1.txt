This package prepares the exact lineage lock before any new protected Internal evaluation.

Run after NEW3_LINEAGE_AND_VALIDATION_INPUT_AUDIT_V1 has completed.

Command:
RUN_NEW3_ORIGINAL3_HYBRID3_LINEAGE_LOCK_PREP_V1.bat

Outputs:
analysis_new3_original3_hybrid3_lineage_lock_v1\NEW3_LINEAGE_CANDIDATE_RANKING.csv
analysis_new3_original3_hybrid3_lineage_lock_v1\NEW3_ORIGINAL3_HYBRID3_LINEAGE_LOCK_PREP.json

Upload both outputs. Internal prediction contents are not read in this stage.

Locked decision path:
1. Compare official Original-3 and primary Modern New-3 on locked Internal.
2. If Modern New-3 underperforms or worsens safety, select exactly one legacy Original-3 member.
3. Evaluate Hybrid-3A = MaxViT + ConvNeXt Joint Ordinal + selected legacy member.
4. Evaluate Hybrid-3B only when Hybrid-3A is structurally or empirically redundant or fails safety.
5. Use equal probabilities only. No unrestricted subset or weight search.
6. Proceed to Multi-View only after the final ensemble passes structure and error-diversity audits.
