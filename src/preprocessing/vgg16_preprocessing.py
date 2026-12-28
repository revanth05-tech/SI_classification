from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.vgg16 import preprocess_input
from PIL import Image 
from collections import Counter

# try:
#      # type: ignore[import-not-found]
# except ImportError as exc:
#     raise ImportError("Pillow is required. Install it with 'python -m pip install Pillow'.") from exc


images = []


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"

classes = sorted([folder.name for folder in DATASET_ROOT.iterdir() if folder.is_dir()])

class_to_idx={
    class_name:index
    for index,class_name in enumerate(classes)
}
print("Class Mapping: ",class_to_idx)

image_paths = []
labels = []

for folder in sorted(DATASET_ROOT.iterdir()):
    if folder.is_dir():
        label = class_to_idx[folder.name]
        
        for file in sorted(folder.iterdir()):
            if file.is_file():
                image_paths.append(file)
                labels.append(label)


print("Total images: ",len(image_paths))
print("Total labels: ",len(labels))

images = []

for file in image_paths:
    try:
        with Image.open(file) as img:
            img = img.convert("RGB")
            img = img.resize((224, 224))

            img_array = np.array(img, dtype=np.float32)
            images.append(img_array)

    except Exception as e:
        print(f"Error processing {file}: {e}")
print("Loaded images: ",len(images))


       
images = np.array(images,dtype=np.float32)
images = preprocess_input(images) 
print("Image shape: ",images.shape)
print("Minimum pixel value: ",images.min())
print("Maximum pixel value: ",images.max())

X_train,X_temp,y_train,y_temp = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

X_val,X_test,y_val,y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training: ",len(X_train),len(y_train))
print("Validation: ",len(X_val),len(y_val))
print("Testing: ",len(X_test),len(y_test))



print("Training distribution: ",Counter(y_train))
print("Validation distribution: ",Counter(y_val))
print("Testing distribution: ",Counter(y_test))


print("X_train type: ",type(X_train))
print("X_val type: ",type(X_val))
print("X_test type: ",type(X_test))


print("X_train:", X_train.dtype, X_train.shape)
print("X_val:", X_val.dtype, X_val.shape)
print("X_test:", X_test.dtype, X_test.shape)
print("y_train:", type(y_train), np.asarray(y_train).dtype, np.asarray(y_train).shape)


y_train = np.asarray(y_train,dtype=np.int32)
y_val = np.asarray(y_val,dtype=np.int32)
y_test = np.asarray(y_test,dtype=np.int32)