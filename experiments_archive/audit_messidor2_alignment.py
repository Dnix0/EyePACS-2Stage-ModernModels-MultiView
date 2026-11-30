from pathlib import Path
import hashlib

import pandas as pd


IMAGE_ROOT = Path(r"D:\messidor2_download\IMAGES\IMAGES")
GRADE_CSV = Path(
    r"D:\messidor2_download"
    r"\Messidor-2 DR Grades"
    r"\messidor_data.csv"
)
PAIR_CSV = Path(r"D:\messidor2_download\messidor-2.csv")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


images = sorted(
    path
    for path in IMAGE_ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

image_names = [path.name for path in images]
image_name_set = set(image_names)

grades = pd.read_csv(GRADE_CSV)
grades.columns = grades.columns.str.strip()
grades["image_id"] = grades["image_id"].astype(str).str.strip()

pairs = pd.read_csv(PAIR_CSV, sep=";")
pairs.columns = pairs.columns.str.strip()

for column in ["left", "right"]:
    pairs[column] = pairs[column].astype(str).str.strip()

pair_long = pd.concat(
    [
        pairs[["left"]]
        .rename(columns={"left": "image_id"})
        .assign(eye="left"),
        pairs[["right"]]
        .rename(columns={"right": "image_id"})
        .assign(eye="right"),
    ],
    ignore_index=True,
)

pair_long["patient_id_external"] = (
    list(range(len(pairs)))
    + list(range(len(pairs)))
)

grade_name_set = set(grades["image_id"])
pair_name_set = set(pair_long["image_id"])

print("MESSIDOR2 ALIGNMENT AUDIT")
print("=" * 100)

print(f"IMAGE_ROOT={IMAGE_ROOT}")
print(f"IMAGE_ROOT_EXISTS={IMAGE_ROOT.exists()}")
print(f"IMAGE_COUNT={len(images)}")
print(f"IMAGE_UNIQUE_NAMES={len(image_name_set)}")

print()
print(f"GRADE_CSV={GRADE_CSV}")
print(f"GRADE_CSV_SHA256={sha256(GRADE_CSV)}")
print(f"GRADE_ROWS={len(grades)}")
print(
    "GRADE_UNIQUE_IMAGE_IDS="
    f"{grades['image_id'].nunique()}"
)
print(
    "GRADE_DUPLICATE_IMAGE_IDS="
    f"{grades['image_id'].duplicated().sum()}"
)

print()
print("GRADE_VALUE_COUNTS")
print(
    grades["adjudicated_dr_grade"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print()
print("GRADABLE_VALUE_COUNTS")
print(
    grades["adjudicated_gradable"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print()
print(f"PAIR_CSV={PAIR_CSV}")
print(f"PAIR_CSV_SHA256={sha256(PAIR_CSV)}")
print(f"PAIR_ROWS={len(pairs)}")
print(f"PAIR_LONG_ROWS={len(pair_long)}")
print(
    "PAIR_UNIQUE_IMAGE_IDS="
    f"{pair_long['image_id'].nunique()}"
)
print(
    "PAIR_DUPLICATE_IMAGE_IDS="
    f"{pair_long['image_id'].duplicated().sum()}"
)

print()
print("SET DIFFERENCES")
print(
    "IMAGES_NOT_IN_GRADES="
    f"{len(image_name_set - grade_name_set)}"
)
print(
    "GRADES_NOT_IN_IMAGES="
    f"{len(grade_name_set - image_name_set)}"
)
print(
    "IMAGES_NOT_IN_PAIRS="
    f"{len(image_name_set - pair_name_set)}"
)
print(
    "PAIRS_NOT_IN_IMAGES="
    f"{len(pair_name_set - image_name_set)}"
)
print(
    "GRADES_NOT_IN_PAIRS="
    f"{len(grade_name_set - pair_name_set)}"
)
print(
    "PAIRS_NOT_IN_GRADES="
    f"{len(pair_name_set - grade_name_set)}"
)

eligible = grades[
    grades["adjudicated_dr_grade"].notna()
    & grades["adjudicated_gradable"].eq(1)
].copy()

eligible["direct_target_geq2"] = (
    eligible["adjudicated_dr_grade"] >= 2
).astype(int)

print()
print("PRIMARY ELIGIBLE SUMMARY")
print(f"ELIGIBLE_N={len(eligible)}")
print(
    "ELIGIBLE_POSITIVE_GEQ2="
    f"{eligible['direct_target_geq2'].sum()}"
)
print(
    "ELIGIBLE_NEGATIVE_LT2="
    f"{len(eligible) - eligible['direct_target_geq2'].sum()}"
)

print()
print("PRIMARY ELIGIBLE GRADE COUNTS")
print(
    eligible["adjudicated_dr_grade"]
    .value_counts()
    .sort_index()
    .to_string()
)

audit = grades.merge(
    pair_long,
    on="image_id",
    how="left",
    validate="one_to_one",
)

audit["image_path"] = audit["image_id"].map(
    {
        path.name: str(path)
        for path in images
    }
)

audit["direct_target_geq2"] = pd.NA

valid_grade = audit["adjudicated_dr_grade"].notna()

audit.loc[
    valid_grade,
    "direct_target_geq2",
] = (
    audit.loc[
        valid_grade,
        "adjudicated_dr_grade",
    ]
    >= 2
).astype(int)

output_path = Path(
    "MESSIDOR2_EXTERNAL_MANIFEST_AUDIT.csv"
)

audit.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig",
)

print()
print(f"OUTPUT={output_path.resolve()}")
print("AUDIT_COMPLETED")