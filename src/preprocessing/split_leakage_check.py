from pathlib import Path
import numpy as np
import hashlib
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"



classes = sorted(
    folder.name for folder in DATASET_ROOT.iterdir()
    if folder.is_dir()
)


class_to_idx = {
    name: index for index,name in enumerate(classes)
}

image_paths = []
labels = []

for folder in sorted(DATASET_ROOT.iterdir()):
    if folder.is_dir():
        for file in sorted(folder.iterdir()):
            if file.is_file():
                image_paths.append(file)
                labels.append(class_to_idx[folder.name])

print("Total images:",len(image_paths))


indices = np.arange(len(image_paths))

train_idx,temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

val_idx,test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=np.array(labels)[temp_idx]
)

train_paths = [image_paths[i] for i in train_idx]
val_paths = [image_paths[i] for i in val_idx]
test_paths = [image_paths[i] for i in test_idx]


print("Training files:",len(train_paths))
print("validation files:",len(val_paths))
print("testing files:",len(test_paths))


def get_hashes(paths):
    hashes= {}
    
    for path in paths:
        with open(path,"rb") as file:
            file_hash = hashlib.sha256(file.read()).hexdigest()
            hashes.setdefault(file_hash,[]).append(path)
            
    return hashes


train_hashes = get_hashes(train_paths)
val_hashes = get_hashes(val_paths)
test_hashes = get_hashes(test_paths)


train_val = set(train_hashes) & set(val_hashes)
train_test = set(train_hashes) & set(test_hashes)
val_test = set(val_hashes) & set(test_hashes)

print("\nDuplicate hashes across splits: ")
print("Training validation: ",len(train_val))
print("Training Testing: ",len(train_test))
print("Validation Testing: ",len(val_test))



def show_duplicates(name, first, second):
    common_hashes = set(first) & set(second)

    print(f"\n{name}:")
    for file_hash in common_hashes:
        print("Hash:", file_hash)
        print("Files:", first[file_hash])
        print("      ", second[file_hash])


show_duplicates("Training - Validation", train_hashes, val_hashes)
show_duplicates("Training - Testing", train_hashes, test_hashes)
show_duplicates("Validation - Testing", val_hashes, test_hashes)

all_hashes = get_hashes(image_paths)

duplicate_groups = {
    file_hash: paths
    for file_hash, paths in all_hashes.items()
    if len(paths) > 1
}

print("\nComplete Dataset Duplicate Summary")
print("Total duplicate groups:", len(duplicate_groups))
print("Files in duplicate groups:", sum(len(paths) for paths in duplicate_groups.values()))
print("Unique images:", len(all_hashes))



conflicting_groups = []

for file_hash, paths in all_hashes.items():
    labels_in_group = {
        class_to_idx[path.parent.name]
        for path in paths
    }

    if len(labels_in_group) > 1:
        conflicting_groups.append(paths)

print("Duplicate groups with different labels:", len(conflicting_groups))

unique_paths = []
unique_labels = []

for paths in all_hashes.values():
    original_path = paths[0]

    unique_paths.append(original_path)
    unique_labels.append(class_to_idx[original_path.parent.name])

print("\nClean Dataset Summary")
print("Original images:", len(image_paths))
print("Unique images:", len(unique_paths))
print("Removed duplicate copies:", len(image_paths) - len(unique_paths))