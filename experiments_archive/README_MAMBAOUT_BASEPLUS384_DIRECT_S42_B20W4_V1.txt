MambaOut Base Plus 384 Direct Seed42 B20W4 V1

Install all files in the project root.
Run:
RUN_MAMBAOUT_BASEPLUS384_DIRECT_S42_B20W4_V1.bat

Locked conditions:
- mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k
- Direct Grade 0/1 vs 2/3/4
- Seed42, input384, B20W4, BF16
- AdamW lr5e-5, weight decay0.05
- warm-up5, max50, patience10
- raw BCE, Validation Best-F1 checkpoint
- Train and Validation only; Internal and External not accessed
- automatic epoch resume via last.pth

Output folder:
outputs_mambaout_baseplus384_direct_s42_b20w4_v1
