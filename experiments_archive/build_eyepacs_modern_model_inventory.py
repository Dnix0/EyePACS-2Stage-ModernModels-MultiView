from pathlib import Path
import csv, json, re, hashlib

ROOT = Path(r"C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView")
OUT = ROOT / "EYEPACS_MODERN_MODEL_RESULT_INVENTORY.csv"
SUMMARY = ROOT / "EYEPACS_MODERN_MODEL_RESULT_INVENTORY_SUMMARY.txt"

MODEL_PATTERNS = {
    "maxvit": ["maxvit"],
    "convnext": ["convnext", "convnextv2"],
    "swinv2": ["swinv2", "swin_v2", "swin-v2"],
    "swin": ["swin"],
    "vit": ["vit", "visiontransformer"],
    "retfound": ["retfound"],
    "densenet": ["densenet"],
}
TASK_PATTERNS = {
    "joint": ["joint", "ordinal", "cumulative"],
    "stage1": ["stage1", "stage_1", "ge1"],
    "stage2": ["stage2", "stage_2", "ge2"],
    "direct": ["direct", "referable", "defb"],
    "cascade": ["cascade", "hard", "soft_product"],
}
SEED_PATTERNS = [("42", ["s42", "seed42", "seed_42"]), ("1234", ["s1234", "seed1234", "seed_1234"]), ("2025", ["s2025", "seed2025", "seed_2025"])]
INTERESTING_EXT = {".json", ".csv", ".py", ".txt", ".log", ".pth", ".pt", ".npz"}

def classify(text, patterns, default="unknown"):
    t=text.lower()
    for name, keys in patterns.items():
        if any(k in t for k in keys):
            return name
    return default

def seed_of(text):
    t=text.lower()
    for seed, keys in SEED_PATTERNS:
        if any(k in t for k in keys):
            return seed
    return "unknown"

def split_of(text):
    t=text.lower()
    if "internal" in t or "test" in t: return "internal_or_test"
    if "validation" in t or "_val" in t or "val_" in t: return "validation"
    if "train" in t: return "train"
    return "unknown"

def role_of(path):
    n=path.name.lower()
    if path.suffix.lower() in {".pth", ".pt"}: return "checkpoint"
    if "prediction" in n or "preds" in n: return "predictions"
    if "metric" in n or "analysis" in n or "audit" in n or "summary" in n: return "metrics_or_audit"
    if path.suffix.lower()==".py": return "script"
    if path.suffix.lower()==".npz": return "array_predictions"
    return "other"

rows=[]
for p in ROOT.rglob("*"):
    if not p.is_file() or p.suffix.lower() not in INTERESTING_EXT:
        continue
    rel=str(p.relative_to(ROOT))
    text=rel.lower()
    if not any(k in text for ks in MODEL_PATTERNS.values() for k in ks):
        continue
    stat=p.stat()
    rows.append({
        "model_family": classify(text, MODEL_PATTERNS),
        "task": classify(text, TASK_PATTERNS),
        "seed": seed_of(text),
        "split": split_of(text),
        "role": role_of(p),
        "file_name": p.name,
        "relative_path": rel,
        "size_mb": round(stat.st_size/1024/1024,3),
        "modified_time": stat.st_mtime,
    })

rows.sort(key=lambda x:(x["model_family"],x["task"],x["seed"],x["split"],x["role"],x["relative_path"]))
with OUT.open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys()) if rows else ["model_family","task","seed","split","role","file_name","relative_path","size_mb","modified_time"])
    w.writeheader(); w.writerows(rows)

# Compact completion matrix
combos={}
for r in rows:
    k=(r["model_family"],r["task"],r["seed"],r["split"])
    combos.setdefault(k,set()).add(r["role"])
lines=[f"Project root: {ROOT}",f"Inventory rows: {len(rows)}","", "Completion matrix:"]
for k in sorted(combos):
    lines.append(" | ".join(k)+" | "+", ".join(sorted(combos[k])))
SUMMARY.write_text("\n".join(lines),encoding="utf-8")
print(f"Created: {OUT}")
print(f"Created: {SUMMARY}")
