
# Tomato Disease Detection
# Step: View Sample Images

import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# Dataset path
DATASET_PATH = Path("dataset/processed/train")

# Get all disease classes
classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

# Display one image from each class
plt.figure(figsize=(18, 12))

for index, class_folder in enumerate(classes):
    # Find an image
    images = list(class_folder.glob("*.jpg"))
    images += list(class_folder.glob("*.jpeg"))
    images += list(class_folder.glob("*.png"))

    if not images:
        print(f"No image found in {class_folder.name}")
        continue

    # Open image
    image = Image.open(images[0]).convert("RGB")

    # Plot image
    plt.subplot(2, 5, index + 1)
    plt.imshow(image)
    plt.title(class_folder.name.replace("Tomato___", ""), fontsize=9)
    plt.axis("off")

plt.suptitle("Sample Images - 10 Tomato Disease Classes")
plt.tight_layout()
plt.show()