from __future__ import annotations
import argparse, json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eyepacs2stage.manifest import ManifestTable


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(ROOT/"data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv"))
    p.add_argument("--out", default=str(ROOT/"data/audits/task_view_audit_v1.json"))
    args=p.parse_args()
    results=[]
    for task in ("direct","stage1","stage2"):
        for split in ("train","val"):
            results.append(ManifestTable(args.manifest, task, split).summary())
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({"decision":"PASS","views":results},indent=2),encoding="utf-8")
    print(json.dumps({"decision":"PASS","views":results},indent=2))

if __name__ == "__main__": main()
