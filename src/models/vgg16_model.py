import tensorflow as tf

from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout
)

from tensorflow.keras.models import Model


base_model = VGG16(
    weights = "imagenet",
    include_top = False,
    input_shape=(224,224,3)
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224,224,3))
x = base_model(inputs)
x = GlobalAveragePooling2D()(x)
x = Dense(128,activation="relu")(x)


x = Dropout(0.5)(x)
outputs = Dense(4,activation="softmax")(x)

model = Model(inputs=inputs,outputs=outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()