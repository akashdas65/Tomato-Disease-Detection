# Tomato Disease Detection
# Step: Check Image Dimensions

from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_PATH = Path("dataset/processed")

image_extensions = [".jpg", ".jpeg", ".png"]

dimensions = Counter()
total_images = 0
corrupted_images = 0

for split in ["train", "val", "test"]:
    split_path = DATASET_PATH / split

    for class_folder in split_path.iterdir():
        if not class_folder.is_dir():
            continue

        for image_path in class_folder.iterdir():
            if image_path.suffix.lower() not in image_extensions:
                continue

            try:
                with Image.open(image_path) as image:
                    dimensions[image.size] += 1
                    total_images += 1

            except Exception:
                corrupted_images += 1
                print("Corrupted:", image_path)

print("\nIMAGE DIMENSION ANALYSIS")
print("-" * 40)

for dimension, count in dimensions.most_common():
    print(f"{dimension}: {count} images")

print("\nTotal valid images:", total_images)
print("Unique dimensions:", len(dimensions))
print("Corrupted images:", corrupted_images)