import tensorflow as tf
import pandas as pd
from pathlib import Path
from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint
from src.models.vgg16_model import model

from src.preprocessing.vgg16_preprocessing import(
    X_train,X_val,X_test,
    y_train,y_val,y_test
)

EPOCHS = 10
BATCH_SIZE = 16

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT/"saved_models"/"vgg16_best.keras"
HISTORY_PATH = PROJECT_ROOT/"results"/"vgg16_training_history.csv"
MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
HISTORY_PATH.parent.mkdir(parents=True,exist_ok=True)


early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val,y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping,model_checkpoint],
    verbose=1
)


history_df = pd.DataFrame(history.history)
history_df.to_csv(HISTORY_PATH,index=False)

print("training history saved: ",HISTORY_PATH)


test_loss,test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(f"VGG16 Test Loss:{test_loss:.4f}")
print(f"VGG16 Test Accuracy: {test_accuracy * 100:.2f}%")


