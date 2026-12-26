import tensorflow as tf
from tensorflow.keras import Sequential  # pyright: ignore[reportMissingModuleSource]
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import RandomFlip,RandomRotation
from tensorflow.keras.layers import (
    Conv2D,
    MaxPool2D,
    Flatten,
    Dense,
)

model = Sequential()
model.add(tf.keras.Input(shape=(224, 224, 3)))
model.add(RandomFlip("horizontal_and_vertical"))
model.add(RandomRotation(0.05))
model.add(Conv2D(
    filters=32,
    kernel_size=(3, 3),
    activation='relu'
))

model.add(MaxPool2D(pool_size=(2,2)))
model.add(Conv2D(
    filters=64,
    kernel_size=(3,3),
    activation='relu'
))
model.add(MaxPool2D(pool_size=(2,2)))


model.add(Conv2D(
    filters=128,
    kernel_size=(3,3),
    activation='relu'
))
model.add(MaxPool2D(pool_size=(2,2)))



model.add(Flatten())
model.add(Dense(
    units=128,
    activation='relu',
))



model.add(Dropout(0.5))
model.add(Dense(
    units=4,
    activation='softmax'
))


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()




