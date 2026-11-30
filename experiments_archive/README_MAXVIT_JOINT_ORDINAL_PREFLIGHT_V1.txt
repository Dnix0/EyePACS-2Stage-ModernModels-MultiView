MaxViT Joint Cumulative Ordinal Seed42 Preflight V1

Purpose
- Prepare the single allowed hierarchy improvement after MaxViT/SwinV2 independent Hard Cascade and Soft Product failed the Direct comparison gate.
- Reuse the official MaxViT Direct protocol and the exact ConvNeXt Joint Ordinal target/loss/monotonic implementation.
- Do not access Internal or External data.

What this audit checks
1. Official MaxViT Direct Seed42 runner and fixed protocol.
2. Existing ConvNeXt Joint Ordinal implementation, losses, two cumulative outputs, and resume logic.
3. Official manifest and hierarchy columns.
4. Exact hashes and candidate paths needed to build the final training runner without guessing.

Run
RUN_MAXVIT_JOINT_ORDINAL_PREFLIGHT_V1.bat

Upload
analysis_maxvit_joint_ordinal_preflight_v1\MAXVIT_JOINT_ORDINAL_PREFLIGHT_V1.json

Next
- PASS_TO_MAXVIT_JOINT_ORDINAL_S42_BUILD: build and run the exact one-change MaxViT Joint Ordinal Seed42 experiment.
- REVIEW_MISSING_OR_AMBIGUOUS_PREREQUISITES: inspect only the reported missing path or ambiguity before training.
