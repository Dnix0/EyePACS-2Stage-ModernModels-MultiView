@echo off
cd /d %~dp0
python run_swinv2_mv_equalmean_direct_s42_v3opt_amp_resume.py %*
pause
