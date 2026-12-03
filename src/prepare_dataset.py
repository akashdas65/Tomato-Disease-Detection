
import random
import shutil
from pathlib import Path

# Reproducible random selection
random.seed(42)

# Original dataset paths
RAW_TRAIN = Path("dataset/raw/train")
RAW_VAL = Path("dataset/raw/val")

# New dataset path
OUTPUT = Path("dataset/processed")

# Image extensions
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Images required per class
TRAIN_COUNT = 400
VAL_COUNT = 50
TEST_COUNT = 50

# Check source folders
if not RAW_TRAIN.exists() or not RAW_VAL.exists():
    raise FileNotFoundError("Original train or val folder missing!")

# Prevent accidental overwriting
if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise FileExistsError(
        "Processed folder is not empty. "
        "Check it before running again."
    )

classes = sorted(
    folder.name for folder in RAW_TRAIN.iterdir()
    if folder.is_dir()
)

val_classes = sorted(
    folder.name for folder in RAW_VAL.iterdir()
    if folder.is_dir()
)

if classes != val_classes:
    raise ValueError("Train and validation classes do not match!")

print("Number of classes:", len(classes))

total = 0

for class_name in classes:

    train_source = RAW_TRAIN / class_name
    val_source = RAW_VAL / class_name

    train_images = sorted(
        f for f in train_source.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    )

    val_images = sorted(
        f for f in val_source.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    )

    if len(train_images) < 450 or len(val_images) < 50:
        raise ValueError(f"Not enough images: {class_name}")

    # Select 450 images from original training data
    selected_train = random.sample(train_images, 450)

    # Divide into train and test
    new_train = selected_train[:400]
    new_test = selected_train[400:]

    # Select 50 validation images
    new_val = random.sample(val_images, 50)

    # Create class folders
    for split in ["train", "val", "test"]:
        (OUTPUT / split / class_name).mkdir(
            parents=True, exist_ok=True
        )

    # Copy training images
    for img in new_train:
        shutil.copy2(
            img, OUTPUT / "train" / class_name / img.name
        )

    # Copy validation images
    for img in new_val:
        shutil.copy2(
            img, OUTPUT / "val" / class_name / img.name
        )

    # Copy testing images
    for img in new_test:
        shutil.copy2(
            img, OUTPUT / "test" / class_name / img.name
        )

    total += 500

    print(f"{class_name}: 500 images selected")

print("\nDataset preparation completed!")
print("Total classes:", len(classes))
print("Total images:", total)
print("Train:", len(classes) * TRAIN_COUNT)
print("Validation:", len(classes) * VAL_COUNT)
print("Test:", len(classes) * TEST_COUNT)
print("Saved at:", OUTPUT)
