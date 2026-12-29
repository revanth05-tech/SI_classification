import tensorflow as tf
import numpy as np
import sys
from pathlib import Path
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.vgg16_preprocessing import X_test, y_test

MODEL_PATH = PROJECT_ROOT / "saved_models" / "vgg16_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

X_test = np.asarray(X_test, dtype=np.float32)
y_test = np.asarray(y_test, dtype=np.int32)
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=8,
    verbose=1
)

print("\nTest Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

print(X_test.shape)
print(y_test.shape)


y_pred = model.predict(
    X_test,
    batch_size=8
)

y_pred = np.argmax(y_pred, axis=1)

print("Predicted labels:", y_pred.shape)

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=['Cloudy', 'Desert', 'Green Area', 'Water'],
    zero_division=0
))


cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Cloudy', 'Desert', 'Green Area', 'Water']
)

display.plot(cmap='Blues', values_format='d')

plt.title("Satellite Image Classification - Confusion Matrix")

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(
    RESULTS_DIR / "vgg16_evaluation_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()