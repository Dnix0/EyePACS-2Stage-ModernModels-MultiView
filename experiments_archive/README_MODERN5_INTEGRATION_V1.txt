1. Back up these existing files:
   src\eyepacs2stage\models.py
   scripts\baselines\run_baseline.py
2. Rename models_modern5_v1.py to models.py and copy it to src\eyepacs2stage\models.py.
3. Rename run_baseline_modern5_v1.py to run_baseline.py and copy it to scripts\baselines\run_baseline.py.
4. Keep trainer.py unchanged. Its 1-logit flattening, AMP, validation-only threshold selection, full checkpointing, and resume checks are compatible.
5. Copy RUN_MODERN5_DIRECT_S42_SMOKE_V1.bat to the project root and run it in fundus_gpu.
6. The smoke test uses only 8 train and 8 validation rows, one epoch, workers=0, and a separate output root.
7. Upload each RUN_COMPLETE.json plus any error console output. Do not start the full five-model run until all smoke tests pass.
