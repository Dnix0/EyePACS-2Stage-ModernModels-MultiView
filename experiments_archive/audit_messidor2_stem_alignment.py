from pathlib import Path
import json

import pandas as pd


ROOT = Path(r"D:\messidor2_download")
IMAGE_ROOT = ROOT / "IMAGES" / "IMAGES"
GRADE_CSV = (
    ROOT
    / "Messidor-2 DR Grades"
    / "messidor_data.csv"
)
PAIR_CSV = ROOT / "messidor-2.csv"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
}


images = sorted(
    path
    for path in IMAGE_ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

image_frame = pd.DataFrame(
    {
        "image_name_actual": [path.name for path in images],
        "image_stem": [path.stem.lower() for path in images],
        "image_path": [str(path) for path in images],
        "actual_extension": [
            path.suffix.lower()
            for path in images
        ],
    }
)

grades = pd.read_csv(GRADE_CSV)
grades.columns = grades.columns.str.strip()
grades["image_id"] = (
    grades["image_id"]
    .astype(str)
    .str.strip()
)
grades["image_stem"] = (
    grades["image_id"]
    .map(lambda value: Path(value).stem.lower())
)
grades["label_extension"] = (
    grades["image_id"]
    .map(lambda value: Path(value).suffix.lower())
)

pairs = pd.read_csv(PAIR_CSV, sep=";")
pairs.columns = pairs.columns.str.strip()

for column in ["left", "right"]:
    pairs[column] = (
        pairs[column]
        .astype(str)
        .str.strip()
    )

pair_long = pd.concat(
    [
        pairs[["left"]]
        .rename(columns={"left": "pair_image_name"})
        .assign(eye="left", pair_row=range(len(pairs))),
        pairs[["right"]]
        .rename(columns={"right": "pair_image_name"})
        .assign(eye="right", pair_row=range(len(pairs))),
    ],
    ignore_index=True,
)

pair_long["image_stem"] = (
    pair_long["pair_image_name"]
    .map(lambda value: Path(value).stem.lower())
)

print("MESSIDOR-2 STEM ALIGNMENT AUDIT")
print("=" * 80)

print(f"ACTUAL_IMAGE_ROWS={len(image_frame)}")
print(
    "ACTUAL_UNIQUE_STEMS="
    f"{image_frame['image_stem'].nunique()}"
)
print(
    "ACTUAL_DUPLICATE_STEMS="
    f"{image_frame['image_stem'].duplicated().sum()}"
)

print()
print(f"GRADE_ROWS={len(grades)}")
print(
    "GRADE_UNIQUE_STEMS="
    f"{grades['image_stem'].nunique()}"
)
print(
    "GRADE_DUPLICATE_STEMS="
    f"{grades['image_stem'].duplicated().sum()}"
)

print()
print(f"PAIR_IMAGE_ROWS={len(pair_long)}")
print(
    "PAIR_UNIQUE_STEMS="
    f"{pair_long['image_stem'].nunique()}"
)
print(
    "PAIR_DUPLICATE_STEMS="
    f"{pair_long['image_stem'].duplicated().sum()}"
)

actual_stems = set(image_frame["image_stem"])
grade_stems = set(grades["image_stem"])
pair_stems = set(pair_long["image_stem"])

print()
print("STEM DIFFERENCES")
print(
    "ACTUAL_NOT_IN_GRADES="
    f"{len(actual_stems - grade_stems)}"
)
print(
    "GRADES_NOT_IN_ACTUAL="
    f"{len(grade_stems - actual_stems)}"
)
print(
    "ACTUAL_NOT_IN_PAIRS="
    f"{len(actual_stems - pair_stems)}"
)
print(
    "PAIRS_NOT_IN_ACTUAL="
    f"{len(pair_stems - actual_stems)}"
)

merged = grades.merge(
    image_frame,
    on="image_stem",
    how="left",
    validate="one_to_one",
)

merged = merged.merge(
    pair_long[
        [
            "image_stem",
            "eye",
            "pair_row",
            "pair_image_name",
        ]
    ],
    on="image_stem",
    how="left",
    validate="one_to_one",
)

merged["patient_id_external"] = (
    "M2_"
    + merged["pair_row"]
    .astype("Int64")
    .astype(str)
    .str.zfill(4)
)

merged["direct_target_geq2"] = pd.NA
valid_grade = merged["adjudicated_dr_grade"].notna()

merged.loc[
    valid_grade,
    "direct_target_geq2",
] = (
    merged.loc[
        valid_grade,
        "adjudicated_dr_grade",
    ]
    >= 2
).astype(int)

merged["primary_eligible"] = (
    merged["image_path"].notna()
    & merged["pair_row"].notna()
    & merged["adjudicated_gradable"].eq(1)
    & merged["adjudicated_dr_grade"].notna()
)

print()
print("EXTENSION CROSS-TAB")
print(
    pd.crosstab(
        merged["label_extension"],
        merged["actual_extension"],
        dropna=False,
    ).to_string()
)

print()
print("FINAL MATCH")
print(
    "MATCHED_IMAGE_PATH="
    f"{merged['image_path'].notna().sum()}"
)
print(
    "MATCHED_PAIR="
    f"{merged['pair_row'].notna().sum()}"
)
print(
    "PRIMARY_ELIGIBLE="
    f"{merged['primary_eligible'].sum()}"
)

eligible = merged.loc[
    merged["primary_eligible"]
].copy()

print(
    "PRIMARY_POSITIVE_GEQ2="
    f"{eligible['direct_target_geq2'].astype(int).sum()}"
)
print(
    "PRIMARY_NEGATIVE_LT2="
    f"{len(eligible) - eligible['direct_target_geq2'].astype(int).sum()}"
)

print()
print("PRIMARY_GRADE_COUNTS")
print(
    eligible["adjudicated_dr_grade"]
    .value_counts()
    .sort_index()
    .to_string()
)

manifest_path = Path(
    "MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv"
)

merged.to_csv(
    manifest_path,
    index=False,
    encoding="utf-8-sig",
)

summary = {
    "actual_images": len(image_frame),
    "grade_rows": len(grades),
    "pair_images": len(pair_long),
    "actual_unique_stems": int(
        image_frame["image_stem"].nunique()
    ),
    "grade_unique_stems": int(
        grades["image_stem"].nunique()
    ),
    "pair_unique_stems": int(
        pair_long["image_stem"