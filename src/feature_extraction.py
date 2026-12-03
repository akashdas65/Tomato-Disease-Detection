# Tomato Disease Detection
# Step: Feature Extraction for Machine Learning Models

from pathlib import Path
import numpy as np
from PIL import Image
import joblib

# Configuration
DATASET_PATH = Path("dataset/processed")
IMAGE_SIZE = (256, 256)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def extract_features(split):

    features = []
    labels = []

    split_path = DATASET_PATH / split

    classes = sorted([
        folder.name
        for folder in split_path.iterdir()
        if folder.is_dir()
    ])

    for label, class_name in enumerate(classes):

        class_path = split_path / class_name

        for image_path in class_path.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            with Image.open(image_path) as image:

                image = image.convert("RGB")
                image = image.resize(IMAGE_SIZE)

                # Normalize pixel values
                image_array = np.array(
                    image, dtype=np.float32
                ) / 255.0

                # Flatten image into a feature vector
                feature_vector = image_array.flatten()

                features.append(feature_vector)
                labels.append(label)

    return np.array(features), np.array(labels)


if __name__ == "__main__":

    for split in ["train", "val", "test"]:

        X, y = extract_features(split)

        print(f"\n{split.upper()} FEATURES")
        print("-" * 40)
        print("Feature shape:", X.shape)
        print("Label shape:", y.shape)
        print("Minimum value:", X.min())
        print("Maximum value:", X.max())

        # Save extracted features
        output_dir = Path("dataset/features")
        output_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(X, output_dir / f"X_{split}.pkl")
        joblib.dump(y, output_dir / f"y_{split}.pkl")

    print("\nFeature extraction completed!")