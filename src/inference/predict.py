import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_PATH = "saved_models/resnet50_best.keras"

CLASS_NAMES = ["Cloudy", "Desert", "Green Area", "Water"]


def load_prediction_model():
    return load_model(MODEL_PATH)


def predict_image(model, image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image = np.array(image, dtype=np.float32)
    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    predictions = model.predict(image, verbose=0)

    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index]) * 100

    return CLASS_NAMES[predicted_index], confidence

