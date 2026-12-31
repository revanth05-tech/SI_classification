import os
import hashlib
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.resnet50 import preprocess_input

DATASET_PATH = "dataset/raw/data"
IMAGE_SIZE = (224, 224)
CLASSES = ["cloudy", "desert", "green_area", "water"]


def remove_duplicates(image_paths, labels):
    unique_images = []
    unique_labels = []
    seen_hashes = set()

    for path, label in zip(image_paths, labels):
        with open(path, "rb") as file:
            image_hash = hashlib.sha256(file.read()).hexdigest()

        if image_hash not in seen_hashes:
            seen_hashes.add(image_hash)
            unique_images.append(path)
            unique_labels.append(label)

    return unique_images, unique_labels


def load_dataset():
    image_paths = []
    labels = []

    for label, class_name in enumerate(CLASSES):
        class_path = os.path.join(DATASET_PATH, class_name)

        for filename in sorted(os.listdir(class_path)):
            path = os.path.join(class_path, filename)

            if os.path.isfile(path):
                image_paths.append(path)
                labels.append(label)

    return remove_duplicates(image_paths, labels)


def preprocess_images(image_paths):
    images = []

    for path in image_paths:
        image = Image.open(path).convert("RGB")
        image = image.resize(IMAGE_SIZE)
        image = np.array(image, dtype=np.float32)
        image = preprocess_input(image)
        images.append(image)

    return np.array(images)


def split_dataset(images, labels):
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.30,
        random_state=42, stratify=labels
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=42, stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_resnet50_data():
    image_paths, labels = load_dataset()
    print("Unique images:", len(image_paths))

    images = preprocess_images(image_paths)
    labels = np.array(labels)

    data = split_dataset(images, labels)

    X_train, X_val, X_test, y_train, y_val, y_test = data

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return data


if __name__ == "__main__":
    get_resnet50_data()
