ConvNeXt V2-Base shared-backbone cumulative ordinal Seed42 gate

Run:
  conda activate fundus_gpu
  cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
  RUN_CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_V1.bat

Expected output:
  outputs_convnext_joint_cumulative_ordinal_s42_v1\

Primary checkpoint selection:
  Validation F1 of P(Grade>=2)

Monotonicity:
  Guaranteed by logit_ge2 = logit_ge1 - softplus(gap), so p_ge2 <= p_ge1.

Gate:
  Keep Seed42 only. Do not expand to seeds 1234 and 2025 before Direct comparison, Grade2 recall, patient-level safety, calibration, and efficiency audit.
