from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"D:\messidor2_download")
IMAGE_ROOT = ROOT / "IMAGES" / "IMAGES"
GRADE_CSV = ROOT / "Messidor-2 DR Grades" / "messidor_data.csv"
PAIR_CSV = ROOT / "messidor-2.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def fail_if_missing(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def main() -> None:
    fail_if_missing(IMAGE_ROOT, "Image root")
    fail_if_missing(GRADE_CSV, "Grade CSV")
    fail_if_missing(PAIR_CSV, "Pair CSV")

    images = sorted(
        p for p in IMAGE_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    image_df = pd.DataFrame({
        "image_name_actual": [p.name for p in images],
        "image_stem": [p.stem.lower() for p in images],
        "image_path": [str(p) for p in images],
        "actual_extension": [p.suffix.lower() for p in images],
    })

    grades = pd.read_csv(GRADE_CSV)
    grades.columns = grades.columns.str.strip()
    required_grade = {
        "image_id", "adjudicated_dr_grade",
        "adjudicated_dme", "adjudicated_gradable"
    }
    missing_grade_cols = required_grade - set(grades.columns)
    if missing_grade_cols:
        raise KeyError(f"Missing grade columns: {sorted(missing_grade_cols)}")
    grades["image_id"] = grades["image_id"].astype(str).str.strip()
    grades["image_stem"] = grades["image_id"].map(
        lambda value: Path(value).stem.lower()
    )
    grades["label_extension"] = grades["image_id"].map(
        lambda value: Path(value).suffix.lower()
    )

    pairs = pd.read_csv(PAIR_CSV, sep=";")
    pairs.columns = pairs.columns.str.strip()
    if not {"left", "right"}.issubset(pairs.columns):
        raise KeyError(f"Expected left/right columns, found: {pairs.columns.tolist()}")
    for column in ("left", "right"):
        pairs[column] = pairs[column].astype(str).str.strip()

    left = pd.DataFrame({
        "pair_image_name": pairs["left"],
        "eye": "left",
        "pair_row": range(len(pairs)),
    })
    right = pd.DataFrame({
        "pair_image_name": pairs["right"],
        "eye": "right",
        "pair_row": range(len(pairs)),
    })
    pair_long = pd.concat([left, right], ignore_index=True)
    pair_long["image_stem"] = pair_long["pair_image_name"].map(
        lambda value: Path(value).stem.lower()
    )

    actual_stems = set(image_df["image_stem"])
    grade_stems = set(grades["image_stem"])
    pair_stems = set(pair_long["image_stem"])

    merged = grades.merge(
        image_df,
        on="image_stem",
        how="left",
        validate="one_to_one",
    )
    merged = merged.merge(
        pair_long[["image_stem", "eye", "pair_row", "pair_image_name"]],
        on="image_stem",
        how="left",
        validate="one_to_one",
    )

    merged["patient_id_external"] = pd.NA
    has_pair = merged["pair_row"].notna()
    merged.loc[has_pair, "patient_id_external"] = (
        "M2_" + merged.loc[has_pair, "pair_row"]
        .astype(int).astype(str).str.zfill(4)
    )

    merged["direct_target_geq2"] = pd.NA
    has_grade = merged["adjudicated_dr_grade"].notna()
    merged.loc[has_grade, "direct_target_geq2"] = (
        merged.loc[has_grade, "adjudicated_dr_grade"].ge(2).astype(int)
    )
    merged["stage1_target_geq1"] = pd.NA
    merged.loc[has_grade, "stage1_target_geq1"] = (
        merged.loc[has_grade, "adjudicated_dr_grade"].ge(1).astype(int)
    )
    merged["stage2_eligible"] = pd.NA
    merged.loc[has_grade, "stage2_eligible"] = (
        merged.loc[has_grade, "adjudicated_dr_grade"].ge(1).astype(int)
    )
    merged["stage2_target_geq2"] = merged["direct_target_geq2"]

    merged["primary_eligible"] = (
        merged["image_path"].notna()
        & merged["pair_row"].notna()
        & merged["adjudicated_gradable"].eq(1)
        & merged["adjudicated_dr_grade"].notna()
    )
    eligible = merged.loc[merged["primary_eligible"]].copy()

    output_manifest = Path("MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv")
    output_summary = Path("MESSIDOR2_STEM_ALIGNMENT_SUMMARY.json")
    merged.to_csv(output_manifest, index=False, encoding="utf-8-sig")

    summary = {
        "decision": "PASS_STEM_ALIGNMENT" if (
            len(actual_stems - grade_stems) == 0
            and len(grade_stems - actual_stems) == 0
            and len(actual_stems - pair_stems) == 0
            and len(pair_stems - actual_stems) == 0
            and merged["image_path"].notna().sum() == len(grades)
            and merged["pair_row"].notna().sum() == len(grades)
        ) else "REVIEW_ALIGNMENT",
        "actual_images": len(image_df),
        "grade_rows": len(grades),
        "pair_images": len(pair_long),
        "actual_unique_stems": int(image_df["image_stem"].nunique()),
        "grade_unique_stems": int(grades["image_stem"].nunique()),
        "pair_unique_stems": int(pair_long["image_stem"].nunique()),
        "actual_duplicate_stems": int(image_df["image_stem"].duplicated().sum()),
        "grade_duplicate_stems": int(grades["image_stem"].duplicated().sum()),
        "pair_duplicate_stems": int(pair_long["image_stem"].duplicated().sum()),
        "actual_not_in_grades": len(actual_stems - grade_stems),
        "grades_not_in_actual": len(grade_stems - actual_stems),
        "actual_not_in_pairs": len(actual_stems - pair_stems),
        "pairs_not_in_actual": len(pair_stems - actual_stems),
        "matched_image_path": int(merged["image_path"].notna().sum()),
        "matched_pair": int(merged["pair_row"].notna().sum()),
        "primary_eligible": int(merged["primary_eligible"].sum()),
        "primary_positive_geq2": int(eligible["direct_target_geq2"].astype(int).sum()),
        "primary_negative_lt2": int(len(eligible) - eligible["direct_target_geq2"].astype(int).sum()),
        "eligible_patients": int(eligible["patient_id_external"].nunique()),
        "grade_counts": {
            str(int(k)): int(v)
            for k, v in eligible["adjudicated_dr_grade"].value_counts().sort_index().items()
        },
        "output_manifest": str(output_manifest.resolve()),
    }
    output_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("MESSIDOR-2 STEM ALIGNMENT AUDIT")
    print("=" * 80)
    print(f"ACTUAL_IMAGE_ROWS={len(image_df)}")
    print(f"ACTUAL_UNIQUE_STEMS={image_df['image_stem'].nunique()}")
    print(f"ACTUAL_DUPLICATE_STEMS={image_df['image_stem'].duplicated().sum()}")
    print(f"GRADE_ROWS={len(grades)}")
    print(f"GRADE_UNIQUE_STEMS={grades['image_stem'].nunique()}")
    print(f"GRADE_DUPLICATE_STEMS={grades['image_stem'].duplicated().sum()}")
    print(f"PAIR_IMAGE_ROWS={len(pair_long)}")
    print(f"PAIR_UNIQUE_STEMS={pair_long['image_stem'].nunique()}")
    print(f"PAIR_DUPLICATE_STEMS={pair_long['image_stem'].duplicated().sum()}")
    print()
    print("STEM DIFFERENCES")
    print(f"ACTUAL_NOT_IN_GRADES={len(actual_stems - grade_stems)}")
    print(f"GRADES_NOT_IN_ACTUAL={len(grade_stems - actual_stems)}")
    print(f"ACTUAL_NOT_IN_PAIRS={len(actual_stems - pair_stems)}")
    print(f"PAIRS_NOT_IN_ACTUAL={len(pair_stems - actual_stems)}")
    print()
    print("EXTENSION CROSS-TAB")
    print(pd.crosstab(
        merged["label_extension"],
        merged["actual_extension"],
        dropna=False,
    ).to_string())
    print()
    print("FINAL MATCH")
    print(f"MATCHED_IMAGE_PATH={merged['image_path'].notna().sum()}")
    print(f"MATCHED_PAIR={merged['pair_row'].notna().sum()}")
    print(f"PRIMARY_ELIGIBLE={merged['primary_eligible'].sum()}")
    print(f"PRIMARY_PATIENTS={eligible['patient_id_external'].nunique()}")
    print(f"PRIMARY_POSITIVE_GEQ2={eligible['direct_target_geq2'].astype(int).sum()}")
    print(f"PRIMARY_NEGATIVE_LT2={len(eligible) - eligible['direct_target_geq2'].astype(int).sum()}")
    print()
    print("PRIMARY_GRADE_COUNTS")
    print(eligible["adjudicated_dr_grade"].value_counts().sort_index().to_string())
    print()
    print(f"DECISION={summary['decision']}")
    print(f"MANIFEST={output_manifest.resolve()}")
    print(f"SUMMARY={output_summary.resolve()}")
    print("AUDIT_COMPLETED")


if __name__ == "__main__":
    main()
