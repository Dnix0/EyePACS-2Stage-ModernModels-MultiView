# GPU smoke tests

Run each command in the `fundus_gpu` environment from the project root.
Set `--path-root` only if the manifest Windows paths are different on this machine.

Recommended first test:

```bat
python scripts\train\run_baseline.py --model densenet121 --task direct --seed 42 --epochs 1 --batch-size 4 --workers 4 --smoke-train-rows 64 --smoke-val-rows 32
```

Resume test:

```bat
python scripts\train\run_baseline.py --model densenet121 --task direct --seed 42 --epochs 2 --batch-size 4 --workers 4 --smoke-train-rows 64 --smoke-val-rows 32 --resume outputs\densenet121_direct_S42\last.pth
```

Then run Stage 1 and Stage 2 smoke tests:

```bat
python scripts\train\run_baseline.py --model densenet121 --task stage1 --seed 42 --epochs 1 --batch-size 4 --workers 4 --smoke-train-rows 64 --smoke-val-rows 32
python scripts\train\run_baseline.py --model densenet121 --task stage2 --seed 42 --epochs 1 --batch-size 4 --workers 4 --smoke-train-rows 64 --smoke-val-rows 32
```
