import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np 
import keras as ks
from keras import models,layers



directory = r"vehicle-detection\Dataset\vehicle-classification\versions\1\Vehicles"

train_data=ks.utils.image_dataset_from_directory(
    directory,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(128,128),
    batch_size=32
)

val_data=ks.utils.image_dataset_from_directory(
    directory,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(128,128),
    batch_size=32
)

print("Classes:", train_data.class_names) 

model=models.Sequential([
    layers.Input(shape=(128,128,3)),
    layers.Rescaling(1./255),
    layers.Conv2D(32,(3,3),activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64,(3,3),activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128,(3,3),activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128,activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(train_data.class_names),activation="softmax")
])

model.compile(
    optimizer="adam",
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']

)
model.summary

history = model.fit(
    x=train_data,
    validation_data=val_data,
    epochs=15
)
loss,accuracy=model.evaluate(val_data)
print("accuracy",accuracy * 100,"%")
model.save("vehicle_model.keras")