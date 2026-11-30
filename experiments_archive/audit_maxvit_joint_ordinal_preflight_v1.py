from pathlib import Path
import json, hashlib, re, traceback

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_maxvit_joint_ordinal_preflight_v1"
OUT.mkdir(exist_ok=True)
RESULT = OUT / "MAXVIT_JOINT_ORDINAL_PREFLIGHT_V1.json"

PROJECTS = [
    ROOT,
    Path(r"C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView"),
]

MAXVIT_DIRECT_NAMES = [
    "run_maxvit_base384_direct_s42_b8w4_v1.py",
]

JOINT_PATTERNS = [
    "*convnext*joint*ordinal*.py",
    "*joint*ordinal*convnext*.py",
    "*joint*cumulative*ordinal*.py",
]

MANIFEST_REL = Path("data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv")

REQUIRED_COLUMNS = [
    "stage1_target_geq1",
    "stage2_eligible",
    "stage2_target_geq2",
    "direct_target_geq2",
]


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def find_exact(names):
    found = []
    for base in PROJECTS:
        if not base.exists():
            continue
        for name in names:
            p = base / name
            if p.exists():
                found.append(p)
            found.extend(x for x in base.rglob(name) if x.is_file())
    return sorted(set(found), key=lambda p: (len(str(p)), str(p).lower()))


def find_patterns(patterns):
    found = []
    for base in PROJECTS:
        if not base.exists():
            continue
        for pattern in patterns:
            found.extend(x for x in base.rglob(pattern) if x.is_file())
    return sorted(set(found), key=lambda p: (len(str(p)), str(p).lower()))


def inspect_python(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    hits = {}
    patterns = {
        "model": r"maxvit_base_tf_384|convnext.*base|create_model",
        "seed": r"\bSEED\b|manual_seed|seed_everything|numpy\.random\.seed",
        "targets": r"stage1_target_geq1|stage2_target_geq2|direct_target_geq2|target_geq1|target_geq2",
        "joint_heads": r"p_ge1|p_ge2|logit_ge1|logit_ge2|head_ge1|head_ge2|num_classes\s*=\s*2",
        "ordinal_loss": r"BCEWithLogitsLoss|binary_cross_entropy|ordinal|cumulative",
        "monotonic": r"monotonic|softplus|cum|minimum\(|clamp|p_ge2\s*<=\s*p_ge1|consistency",
        "resume": r"last\.pth|optimizer|rng|early|resume|generator_state",
        "protocol": r"PROTOCOL|protocol",
    }
    for key, pat in patterns.items():
        selected = []
        rgx = re.compile(pat, re.I)
        for i, line in enumerate(lines, 1):
            if rgx.search(line):
                selected.append({"line": i, "text": line[:500]})
        hits[key] = selected[:80]
    return {
        "path": str(path),
        "sha256": sha256(path),
        "size": path.stat().st_size,
        "line_count": len(lines),
        "hits": hits,
    }


def main():
    report = {
        "protocol": "MAXVIT_JOINT_ORDINAL_PREFLIGHT_V1",
        "decision": "FAIL",
        "purpose": "Lock a one-change MaxViT shared-backbone joint cumulative ordinal Seed42 experiment after independent two-stage failure.",
        "internal_access": False,
        "external_access": False,
        "planned_change": {
            "backbone": "maxvit_base_tf_384.in21k_ft_in1k",
            "input_size": 384,
            "seed": 42,
            "physical_batch": 8,
            "workers": 4,
            "max_epochs": 50,
            "warmup_epochs": 5,
            "patience": 10,
            "optimizer": "AdamW",
            "learning_rate": 5e-5,
            "precision": "BF16",
            "outputs": ["P(Grade>=1)", "P(Grade>=2)"],
            "primary_endpoint": "P(Grade>=2)",
            "comparison": "official MaxViT Direct Seed42 Validation",
            "allowed_change": "Replace one direct binary head/objective with shared-backbone two-output cumulative ordinal objective only.",
            "forbidden": [
                "Internal or External access",
                "threshold grid search beyond the existing exact-F1 rule",
                "new augmentation search",
                "learning-rate search",
                "weighted loss search",
                "multiple monotonic formulations",
            ],
        },
        "blockers": [],
    }
    try:
        direct = find_exact(MAXVIT_DIRECT_NAMES)
        joint = find_patterns(JOINT_PATTERNS)
        report["maxvit_direct_candidates"] = [inspect_python(p) for p in direct]
        report["convnext_joint_candidates"] = [inspect_python(p) for p in joint]

        manifest = None
        for base in PROJECTS:
            p = base / MANIFEST_REL
            if p.exists():
                manifest = p
                break
        if manifest is None:
            report["blockers"].append("Official two-stage manifest not found")
        else:
            import pandas as pd
            df = pd.read_csv(manifest, nrows=10)
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            report["manifest"] = {
                "path": str(manifest),
                "sha256": sha256(manifest),
                "columns": list(df.columns),
                "missing_required_columns": missing,
            }
            if missing:
                report["blockers"].append("Manifest missing required columns: " + ", ".join(missing))

        if not direct:
            report["blockers"].append("Official MaxViT Direct Seed42 runner not found")
        if not joint:
            report["blockers"].append("ConvNeXt Joint Ordinal runner not found; exact objective cannot yet be inherited")

        if direct:
            text = direct[0].read_text(encoding="utf-8", errors="replace")
            required_direct = ["maxvit_base_tf_384.in21k_ft_in1k", "BATCH=8", "WORKERS=4", "INPUT=384"]
            absent = [x for x in required_direct if x not in text.replace(" ", "") and x not in text]
            report["maxvit_direct_protocol_absent_tokens"] = absent
            if absent:
                report["blockers"].append("MaxViT Direct runner protocol tokens need manual review: " + ", ".join(absent))

        if report["blockers"]:
            report["decision"] = "REVIEW_MISSING_OR_AMBIGUOUS_PREREQUISITES"
        else:
            report["decision"] = "PASS_TO_MAXVIT_JOINT_ORDINAL_S42_BUILD"

    except Exception as e:
        report["fatal_error"] = repr(e)
        report["traceback"] = traceback.format_exc()
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("OUTPUT=", OUT)

if __name__ == "__main__":
    main()
