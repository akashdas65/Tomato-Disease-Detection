# Tomato Disease Detection
# Step: Create and Verify Label Mapping

from pathlib import Path
import json

# Dataset path
DATASET_PATH = Path("dataset/processed/train")

# Get class names in sorted order
classes = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

# Create label mapping
label_mapping = {
    class_name: index
    for index, class_name in enumerate(classes)
}

# Display mapping
print("\nTOMATO DISEASE LABEL MAPPING")
print("-" * 45)

for class_name, label in label_mapping.items():
    print(f"{label}: {class_name}")

# Save mapping
output_path = Path("dataset/processed/label_mapping.json")

with open(output_path, "w") as file:
    json.dump(label_mapping, file, indent=4)

print("\nTotal classes:", len(label_mapping))
print("Mapping saved to:", output_path)