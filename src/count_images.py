
from pathlib import Path

dataset_path = Path("dataset/raw")

for split in ["train", "val"]:
    split_path = dataset_path / split

    print(f"\n{split.upper()} DATASET")
    print("-" * 40)

    total = 0

    for class_folder in sorted(split_path.iterdir()):
        if class_folder.is_dir():
            count = sum(
                1 for f in class_folder.iterdir()
                if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
            )

            total += count
            print(f"{class_folder.name}: {count}")

    print("Total images:", total)
