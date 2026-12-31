import os
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.models.resnet50_model import build_resnet50_model
from src.preprocessing.resnet50_preprocessing import get_resnet50_data

os.makedirs("saved_models", exist_ok=True)
os.makedirs("results", exist_ok=True)

EPOCHS = 10
BATCH_SIZE = 8

X_train, X_val, X_test, y_train, y_val, y_test = get_resnet50_data()

model = build_resnet50_model()

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "saved_models/resnet50_best.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

pd.DataFrame(history.history).to_csv(
    "results/resnet50_training_history.csv",
    index=False
)

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, batch_size=BATCH_SIZE
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100)
