import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np 
import keras 

from tensorflow.keras import layers,models

directory = r"vehicle-detection\Dataset\vehicle-classification\versions\1\Vehicles"

train_data=keras.utils.image_dataset_from_directory(
    directory,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(128,128),
    batch_size=32
)

val_data=keras.utils.image_dataset_from_directory(
    directory,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(128,128),
    batch_size=32
)

print("Classes:", train_data.class_names)
