# This File is Mainly Focused on  :  Dataset Loading,Label encoding,Image preprocessing,Dataset splitting,Validation,RGB conversion,Normalization



from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"

classes = []
classes_with_idx = {}
image_paths = []
images = []
labels = []

for folder in sorted(DATASET_ROOT.iterdir()):
    if folder.is_dir():
        classes.append(folder.name)
        for index,folder in enumerate(classes):
            classes_with_idx[folder] = index


for folder in sorted(DATASET_ROOT.iterdir()):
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
            
            img_array = np.array(img)
            normalized_img = img_array/ np.float32(255.0)
            
            images.append(normalized_img)
            labels.append(label)

    except Exception as e:
        print(f"Error processing {file}: {e}")

# print("Total image paths: ",len(image_paths))
# print("Processed images: ",len(images))
# print("Total label: ",len(labels))

# print("First images dimensions: ",images[0].size)
# print("First image mode: ",images[0].mode)
# print("First image label: ",labels[0])


# print("Total images:", len(images))
# print("Image shape:", images[0].shape)
# print("Normalized minimum:", np.min(images[0]))
# print("Normalized maximum:", np.max(images[0]))
# print("Normalized dtype:", images[0].dtype)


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


print("Training images:", len(X_train))
print("Remaining images:", len(X_temp))

print("Training labels:", len(y_train))
print("Remaining labels:", len(y_temp))
print("Training:", len(X_train), len(y_train))
print("Validation:", len(X_val), len(y_val))
print("Testing:", len(X_test), len(y_test))



# unique_lables,counts = np.unique(labels,return_counts=True)
# # print(labels)
# # print(unique_lables)
# # print(counts)
# print(classes)
# print(classes_with_idx)
# print(y_train)


# for name,dataset in [("Training",y_train),
#                     ("Validation",y_val),
#                     ("Testing",y_test)]:
#     unique_labels,counts = np.unique(dataset,return_counts=True)
    
#     print(f"\n{name} Distribution:")
#     print(f"Unique labels:",unique_labels)
#     print("Counts: ",counts)

# X_train_df = pd.DataFrame(X_train)
# print(X_train_df.shape)


print(np.array(X_train).shape)
print(np.array(X_val).shape)
print(np.array(X_test).shape)
print(np.array(X_train[0]).dtype)
print("Min : ",np.min(X_train))
print("Max : ",np.max(X_train))
print("All Values between 0 and 1: ",np.all((np.array(X_train) >= 0)&(np.array(X_train)<=1)))












