from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from collections import Counter
from sklearn.model_selection import train_test_split
# from tensorflow.keras.applications.vgg16 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset" / "raw" / "data"

classes = sorted(
    folder.name for folder in DATASET_ROOT.iterdir()
    if folder.is_dir()
)

class_to_idx = {
    name: index for index, name in enumerate(classes)
}

print("Class Mapping:", class_to_idx)

# Collect unique images using SHA-256
unique_images = {}

for folder in sorted(DATASET_ROOT.iterdir()):
    if folder.is_dir():
        label = class_to_idx[folder.name]

        for file in sorted(folder.iterdir()):
            if file.is_file():
                with open(file, "rb") as f:
                    file_hash = hashlib.sha256(f.read()).hexdigest()

                unique_images.setdefault(file_hash, (file, label))

image_paths = [item[0] for item in unique_images.values()]
labels = [item[1] for item in unique_images.values()]

print("Original images: 5631")
print("Unique images:", len(image_paths))
print("Removed duplicates:", 5631 - len(image_paths))

# Load and preprocess images
images = []
valid_labels = []

for file, label in zip(image_paths, labels):
    try:
        with Image.open(file) as img:
            img = img.convert("RGB")
            img = img.resize((224, 224))
            images.append(np.array(img, dtype=np.float32))
            valid_labels.append(label)

    except Exception as e:
        print(f"Error processing {file}: {e}")

images = np.asarray(images, dtype=np.float32)
images = images/np.float32(255.0)

labels = np.asarray(valid_labels, dtype=np.int32)

print("Loaded images:", len(images))
print("Image shape:", images.shape)

# Dataset splitting: 70% / 15% / 15%
X_train, X_temp, y_train, y_temp = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nClean Dataset Split")
print("Training:", len(X_train), len(y_train))
print("Validation:", len(X_val), len(y_val))
print("Testing:", len(X_test), len(y_test))

print("\nClass distributions")
print("Training:", Counter(y_train))
print("Validation:", Counter(y_val))
print("Testing:", Counter(y_test))

print("\nData shapes")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)
print("Label dtype:", y_train.dtype)
