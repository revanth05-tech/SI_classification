import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from src.preprocessing.resnet50_preprocessing import get_resnet50_data


CLASSES = ["Cloudy","Desert","Green Area","Water"]
os.makedirs("results",exist_ok=True)


X_train, X_val, X_test, y_train, y_val, y_test = get_resnet50_data()

model = load_model("saved_models/resnet50_best.keras")

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, batch_size=8
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100)


y_pred = np.argmax(model.predict(X_test, batch_size=8), axis=1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=CLASSES))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("ResNet50 Confusion Matrix")
plt.tight_layout()

plt.savefig("results/resnet50_confusion_matrix.png")
plt.close()

print("Confusion matrix saved successfully.")