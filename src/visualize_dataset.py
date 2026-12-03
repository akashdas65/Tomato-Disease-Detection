# Tomato Disease Detection
# Step: Dataset Visualization (EDA)

import matplotlib.pyplot as plt
from pathlib import Path

# Dataset path
DATASET_PATH = Path("dataset/processed")

# Dataset splits
splits = ["train", "val", "test"]

# Store image counts
class_counts = {}

for split in splits:
    split_path = DATASET_PATH / split
    class_counts[split] = {}

    for class_folder in sorted(split_path.iterdir()):
        if class_folder.is_dir():
            image_count = len([
                file for file in class_folder.iterdir()
                if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ])

            class_counts[split][class_folder.name] = image_count

# Plot class distribution
classes = list(class_counts["train"].keys())

train_counts = [class_counts["train"][c] for c in classes]
val_counts = [class_counts["val"][c] for c in classes]
test_counts = [class_counts["test"][c] for c in classes]

x = range(len(classes))
width = 0.25

plt.figure(figsize=(16, 7))

plt.bar(
    [i - width for i in x],
    train_counts,
    width,
    label="Train"
)

plt.bar(
    x,
    val_counts,
    width,
    label="Validation"
)

plt.bar(
    [i + width for i in x],
    test_counts,
    width,
    label="Test"
)

plt.xlabel("Tomato Disease Classes")
plt.ylabel("Number of Images")
plt.title("Tomato Disease Dataset Distribution")

plt.xticks(x, classes, rotation=45, ha="right")
plt.legend()
plt.tight_layout()

# Save graph
plt.savefig("dataset_distribution.png", dpi=300)

plt.show()

print("Dataset visualization completed!")
print("Graph saved as dataset_distribution.png")