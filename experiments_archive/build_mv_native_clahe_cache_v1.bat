@echo off
cd /d %~dp0
python build_mv_native_clahe_cache_v1.py --workers 8
pause
