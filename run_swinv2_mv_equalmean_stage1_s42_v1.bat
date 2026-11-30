@echo off
cd /d %~dp0
python run_swinv2_mv_equalmean_twostage_s42_v1.py --task stage1 --batch-size 4 --accum-steps 4 --workers 4 --forward-mode batched --amp bf16
pause
