EyePACS Independent Two-Stage Multi-Seed V2.1 - Windows spawn fix

Fix: DataLoader worker_init_fn is now a pickle-safe top-level seed_worker wrapped with functools.partial.
The V2 local closure caused: AttributeError: Can't pickle local object make_worker_init.<locals>.worker_init

Replace the V2 files in the project root with these V2.1 files.
Do not delete the failed V2 output folder. V2.1 uses new *_oneclick_v2_1 output folders.

Audit:
python audit_twostage_multiseed_v2_1.py --models maxvit swinv2 --seeds 1234 2025

Recommended smoke test, one job:
python run_twostage_multiseed_v2_1.py --train-one maxvit 1 1234

If the first epoch starts normally, stop only if desired; the run will resume from last.pth after an epoch checkpoint exists.
Then run all eight jobs:
python run_twostage_multiseed_v2_1.py --models maxvit swinv2 --seeds 1234 2025

After all eight jobs complete:
python analyze_twostage_multiseed_v2_1.py --models maxvit swinv2 --seeds 1234 2025
