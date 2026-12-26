import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))

import numpy as np
from src.models.model import model

from src.preprocessing.preprocessing import(
    X_train,X_val,X_test,
    y_train,y_val,y_test
)
EPOCHS = 10
BATCH_SIZE = 16



X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

y_train = np.asarray(y_train, dtype=np.int32)
y_val = np.asarray(y_val, dtype=np.int32)
y_test = np.asarray(y_test, dtype=np.int32)




MODEL_DIR = PROJECT_ROOT / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    filepath=str(MODEL_DIR / "augmented_model.keras"),
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, model_checkpoint]
)
history_df = pd.DataFrame(history.history)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

history_df.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=0
)

print("\nTest Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")
y_pred = model.predict(X_test, batch_size=BATCH_SIZE)
y_pred = np.argmax(y_pred, axis=1)

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=['cloudy', 'desert', 'green_area', 'water']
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
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()