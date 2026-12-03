# Tomato Disease Detection
# Step: Image Preprocessing and Normalization

from pathlib import Path
import numpy as np
from PIL import Image

# Dataset configuration
DATASET_PATH = Path("dataset/processed")
IMAGE_SIZE = (256, 256)

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def load_dataset(split):
    images = []
    labels = []

    split_path = DATASET_PATH / split

    classes = sorted([
        folder.name
        for folder in split_path.iterdir()
        if folder.is_dir()
    ])

    for class_name in classes:
        class_path = split_path / class_name

        for image_path in class_path.iterdir():
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = image.resize(IMAGE_SIZE)

                # Convert image to NumPy array
                image_array = np.array(image, dtype=np.float32)

                # Normalize pixel values from 0-255 to 0-1
                image_array = image_array / 255.0

                images.append(image_array)
                labels.append(classes.index(class_name))

    return np.array(images), np.array(labels), classes


if __name__ == "__main__":

    for split in ["train", "val", "test"]:
        X, y, classes = load_dataset(split)

        print(f"\n{split.upper()} DATASET")
        print("-" * 35)
        print("Images shape:", X.shape)
        print("Labels shape:", y.shape)
        print("Minimum pixel value:", X.min())
        print("Maximum pixel value:", X.max())
        print("Number of classes:", len(classes))

    print("\nPreprocessing verification completed!")