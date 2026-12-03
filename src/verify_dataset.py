
from pathlib import Path

DATASET = Path("dataset/processed")

splits = ["train", "val", "test"]

expected = {
    "train": 400,
    "val": 50,
    "test": 50
}

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

grand_total = 0

for split in splits:

    split_path = DATASET / split
    print(f"\n{split.upper()} DATASET")
    print("-" * 40)

    total = 0

    for folder in sorted(split_path.iterdir()):

        if folder.is_dir():

            images = [
                f for f in folder.iterdir()
                if f.is_file()
                and f.suffix.lower() in extensions
            ]

            count = len(images)
            total += count

            status = "OK" if count == expected[split] else "ERROR"

            print(f"{folder.name}: {count} [{status}]")

    print("Total:", total)
    grand_total += total

print("\nGRAND TOTAL:", grand_total)
print("Expected total: 5000")

if grand_total == 5000:
    print("DATASET VERIFICATION SUCCESSFUL!")
else:
    print("PLEASE CHECK DATASET!")
