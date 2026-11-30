from pathlib import Path

import pandas as pd


paths = [
    Path(r"D:\messidor2_download\messidor-2.csv"),
    Path(
        r"D:\messidor2_download"
        r"\Messidor-2 DR Grades"
        r"\messidor_data.csv"
    ),
]

image_root = Path(
    r"D:\messidor2_download"
    r"\IMAGES"
    r"\IMAGES"
)

print("=" * 100)
print(f"IMAGE_ROOT={image_root}")
print(f"IMAGE_ROOT_EXISTS={image_root.exists()}")

if image_root.exists():
    image_files = [
        path
        for path in image_root.rglob("*")
        if path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
            ".bmp",
        }
    ]

    print(f"IMAGE_FILE_COUNT={len(image_files)}")
    print("IMAGE_EXAMPLES")

    for path in image_files[:10]:
        print(path)

for path in paths:
    print()
    print("=" * 100)
    print(f"PATH={path}")
    print(f"EXISTS={path.exists()}")

    if not path.exists():
        print("STATUS=NOT_FOUND")
        continue

    try:
        frame = pd.read_csv(path)

        print("STATUS=READ_OK")
        print(f"SHAPE={frame.shape}")
        print(f"COLUMNS={frame.columns.tolist()}")

        print()
        print("HEAD")
        print(frame.head().to_string(index=False))

        print()
        print("NULL_COUNTS")
        print(frame.isna().sum().to_string())

        print()
        print("UNIQUE_COUNTS")
        print(frame.nunique(dropna=False).to_string())

        print()
        print("DUPLICATED_FULL_ROWS")
        print(int(frame.duplicated().sum()))

    except Exception as error:
        print("STATUS=READ_ERROR")
        print(f"ERROR_TYPE={type(error).__name__}")
        print(f"ERROR_MESSAGE={error}")