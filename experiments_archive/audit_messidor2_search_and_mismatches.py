from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(r"D:\messidor2_download")
IMAGE_ROOT = ROOT / "IMAGES" / "IMAGES"
GRADE_CSV = ROOT / "Messidor-2 DR Grades" / "messidor_data.csv"
PAIR_CSV = ROOT / "messidor-2.csv"
OUTPUT_ROOT = Path.cwd()

SEARCH_EXTENSIONS = {
    ".csv", ".xls", ".xlsx", ".txt", ".tsv",
    ".zip", ".7z", ".rar"
}
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"
}
LABEL_KEYWORDS = (
    "grade", "label", "annotation", "adjudicat",
    "ground", "truth", "diagnosis", "dr"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_lines(name: str, values) -> Path:
    path = OUTPUT_ROOT / name
    path.write_text("\n".join(str(v) for v in values), encoding="utf-8")
    return path


def main():
    if not ROOT.exists():
        raise FileNotFoundError(f"Messidor-2 root not found: {ROOT}")
    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(f"Image root not found: {IMAGE_ROOT}")
    if not GRADE_CSV.exists():
        raise FileNotFoundError(f"Grade CSV not found: {GRADE_CSV}")
    if not PAIR_CSV.exists():
        raise FileNotFoundError(f"Pair CSV not found: {PAIR_CSV}")

    all_files = sorted(path for path in ROOT.rglob("*") if path.is_file())
    candidate_files = [
        path for path in all_files
        if path.suffix.lower() in SEARCH_EXTENSIONS
    ]
    label_candidates = [
        path for path in all_files
        if any(keyword in str(path).lower() for keyword in LABEL_KEYWORDS)
    ]
    image_files = sorted(
        path for path in IMAGE_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    by_extension = {}
    for extension in sorted(SEARCH_EXTENSIONS):
        matches = [p for p in candidate_files if p.suffix.lower() == extension]
        by_extension[extension] = matches
        safe = extension.lstrip(".")
        write_lines(f"messidor2_all_{safe}.txt", matches)

    write_lines("messidor2_all_file_paths.txt", all_files)
    write_lines("messidor2_label_candidate_paths.txt", label_candidates)

    grades = pd.read_csv(GRADE_CSV)
    grades.columns = grades.columns.str.strip()
    if "image_id" not in grades.columns:
        raise KeyError(f"image_id column missing: {grades.columns.tolist()}")
    grades["image_id"] = grades["image_id"].astype(str).str.strip()

    pairs = pd.read_csv(PAIR_CSV, sep=";")
    pairs.columns = pairs.columns.str.strip()
    required_pair_columns = {"left", "right"}
    if not required_pair_columns.issubset(pairs.columns):
        raise KeyError(f"Pair columns missing: {pairs.columns.tolist()}")
    for column in ["left", "right"]:
        pairs[column] = pairs[column].astype(str).str.strip()

    image_names = {path.name for path in image_files}
    grade_ids = set(grades["image_id"])
    pair_ids = set(pairs["left"]) | set(pairs["right"])

    images_without_grade = sorted(image_names - grade_ids)
    labels_without_image = sorted(grade_ids - image_names)
    images_without_pair = sorted(image_names - pair_ids)
    pairs_without_image = sorted(pair_ids - image_names)

    write_lines("messidor2_png_without_grade.txt", images_without_grade)
    write_lines("messidor2_labels_without_image.txt", labels_without_image)
    write_lines("messidor2_images_without_pair.txt", images_without_pair)
    write_lines("messidor2_pairs_without_image.txt", pairs_without_image)

    summary = {
        "root": str(ROOT),
        "image_root": str(IMAGE_ROOT),
        "grade_csv": str(GRADE_CSV),
        "pair_csv": str(PAIR_CSV),
        "grade_csv_sha256": sha256(GRADE_CSV),
        "pair_csv_sha256": sha256(PAIR_CSV),
        "all_file_count": len(all_files),
        "image_count": len(image_files),
        "unique_image_names": len(image_names),
        "grade_rows": len(grades),
        "unique_grade_image_ids": grades["image_id"].nunique(),
        "pair_rows": len(pairs),
        "unique_pair_image_ids": len(pair_ids),
        "images_without_grade": len(images_without_grade),
        "labels_without_image": len(labels_without_image),
        "images_without_pair": len(images_without_pair),
        "pairs_without_image": len(pairs_without_image),
        "candidate_counts_by_extension": {
            key: len(value) for key, value in by_extension.items()
        },
        "label_candidate_count": len(label_candidates),
    }

    (OUTPUT_ROOT / "messidor2_search_and_mismatch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_lines = [
        "MESSIDOR-2 SEARCH AND MISMATCH AUDIT",
        "=" * 80,
        f"ROOT={ROOT}",
        f"ROOT_EXISTS={ROOT.exists()}",
        f"IMAGE_ROOT={IMAGE_ROOT}",
        f"IMAGE_ROOT_EXISTS={IMAGE_ROOT.exists()}",
        f"GRADE_CSV={GRADE_CSV}",
        f"GRADE_CSV_EXISTS={GRADE_CSV.exists()}",
        f"PAIR_CSV={PAIR_CSV}",
        f"PAIR_CSV_EXISTS={PAIR_CSV.exists()}",
        "",
        f"ALL_FILE_COUNT={len(all_files)}",
        f"IMAGE_COUNT={len(image_files)}",
        f"UNIQUE_IMAGE_NAMES={len(image_names)}",
        f"GRADE_ROWS={len(grades)}",
        f"UNIQUE_GRADE_IMAGE_IDS={grades['image_id'].nunique()}",
        f"PAIR_ROWS={len(pairs)}",
        f"UNIQUE_PAIR_IMAGE_IDS={len(pair_ids)}",
        "",
        f"PNG_WITHOUT_GRADE={len(images_without_grade)}",
        f"LABELS_WITHOUT_IMAGE={len(labels_without_image)}",
        f"IMAGES_WITHOUT_PAIR={len(images_without_pair)}",
        f"PAIRS_WITHOUT_IMAGE={len(pairs_without_image)}",
        "",
        "CANDIDATE_COUNTS_BY_EXTENSION",
    ]
    for extension, paths in by_extension.items():
        report_lines.append(f"{extension}={len(paths)}")
    report_lines.extend([
        "",
        f"LABEL_CANDIDATE_COUNT={len(label_candidates)}",
        "",
        "GRADE_VALUE_COUNTS",
        grades["adjudicated_dr_grade"].value_counts(dropna=False).sort_index().to_string()
        if "adjudicated_dr_grade" in grades.columns else "COLUMN_NOT_FOUND",
        "",
        "GRADABLE_VALUE_COUNTS",
        grades["adjudicated_gradable"].value_counts(dropna=False).sort_index().to_string()
        if "adjudicated_gradable" in grades.columns else "COLUMN_NOT_FOUND",
        "",
        "AUDIT_COMPLETED",
    ])
    write_lines("messidor2_search_and_mismatch_audit.txt", report_lines)

    print("[PASS] Messidor-2 search and mismatch audit completed.")
    print(f"PNG_WITHOUT_GRADE={len(images_without_grade)}")
    print(f"LABELS_WITHOUT_IMAGE={len(labels_without_image)}")
    print(f"LABEL_CANDIDATE_COUNT={len(label_candidates)}")
    print("OUTPUT=messidor2_search_and_mismatch_audit.txt")


if __name__ == "__main__":
    main()
