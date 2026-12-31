import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from src.models.model import model
# from src.preprocessing.vgg16_clean_preprocessing import (
#     get_vgg16_data
# )
from src.preprocessing.cnn_clean_preprocessing import (
    X_train, X_val, X_test,
    y_train, y_val, y_test
)
EPOCHS = 10
BATCH_SIZE = 16

os.makedirs("saved_models", exist_ok=True)
os.makedirs("results", exist_ok=True)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "saved_models/cnn_clean_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, checkpoint]
)

history_df = pd.DataFrame(history.history)
history_df.to_csv(
    "results/cnn_clean_training_history.csv",
    index=False
)


test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE
)

print("\nCNN Clean Test Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100)


y_pred = np.argmax(
    model.predict(X_test, batch_size=BATCH_SIZE),
    axis=1
)

print("\nCNN Clean Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Cloudy", "Desert", "Green Area", "Water"]
))

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cloudy", "Desert", "Green Area", "Water"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("CNN Clean Confusion Matrix")
plt.savefig("results/cnn_clean_confusion_matrix.png", dpi=300)
plt.close()
