EXP_MSE Ordinal Candidate Audit V2 (No Git Required)

Reason for V2
- V1 failed with WinError 2 because git.exe was not installed or was not on PATH.
- V2 uses Python standard-library HTTPS download from the official GitHub codeload endpoint.
- It does not require Git, GitHub Desktop, curl, PowerShell download commands, or extra pip packages.

Official repository
https://github.com/Trustworthy-AI-UU-NKI/Ordinal-DR-Grading

Run
1. Put all files in the EyePACS_2Stage_ModernModels_MultiView project root.
2. Activate fundus_gpu.
3. Run RUN_EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V2.bat.

Output
analysis_exp_mse_ordinal_candidate_v2\EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V2.json

Data protection
- No Internal or External data is read.
- No hyperparameter search is performed.
- No lambda/default is guessed. The audit records only values found in official files.
