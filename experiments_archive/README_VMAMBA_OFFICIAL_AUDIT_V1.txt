Purpose
- Non-destructive prerequisite audit for official VMamba-Tiny.
- It does not install packages and does not modify fundus_gpu.

Run
1. Copy the JSON, PY, and BAT files to the EyePACS project root.
2. Activate fundus_gpu.
3. Run RUN_VMAMBA_NATIVE_PREREQUISITE_AUDIT_V1.bat.
4. Upload vmamba_native_prerequisite_audit_v1/VMAMBA_NATIVE_PREREQUISITE_AUDIT.json.

Interpretation
- RUN_OFFICIAL_NATIVE_SMOKE: native selective-scan imports already exist; proceed to pinned official repo smoke test.
- USE_WSL2_SEPARATE_ENV: do not compile inside fundus_gpu; prepare a separate WSL2/Linux VMamba environment.
- CREATE_WSL2_OR_SEPARATE_LINUX_ENV: native dependencies are missing and WSL2 was not detected.

Important
- Do not pip-install random Windows wheels.
- Do not downgrade or alter the existing fundus_gpu environment.
- Do not replace VMamba before documenting native and WSL2/Linux feasibility.
