from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"

classes = []
classes_with_idx = {}
image_paths = []
images = []
labels = []

for folder in DATASET_ROOT.iterdir():
    if folder.is_dir():
        classes.append(folder.name)
        for index,folder in enumerate(classes):
            classes_with_idx[folder] = index


for folder in DATASET_ROOT.iterdir():
    if folder.is_dir():
        label = classes_with_idx[folder.name]
        for file in folder.iterdir():
            if file.is_file():
                image_paths.append((file,label))
# print(image_paths[:5])
# print(len(image_paths))

for file, label in image_paths:
    try:
        with Image.open(file) as img:
            img = img.convert("RGB")
            img = img.resize((224, 224))

            images.append(img.copy())
            labels.append(label)

    except Exception as e:
        print(f"Error processing {file}: {e}")

print("Total image paths: ",len(image_paths))
print("Processed images: ",len(images))
print("Total label: ",len(labels))

print("First images dimensions: ",images[0].size)
print("First image mode: ",images[0].mode)
print("First image label: ",labels[0])
