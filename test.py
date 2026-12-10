
import json
import numpy as np
from keras.models import load_model
from keras.utils import load_img, img_to_array

# Load model and classes
model = load_model("vehicle_model.keras")

with open("class_names.json") as f:
    class_names = json.load(f)

# Load image
img = load_img("img1.jpg", target_size=(128, 128))
img = np.expand_dims(img_to_array(img), axis=0)

# Predict
pred = model.predict(img, verbose=0)[0]
index = np.argmax(pred)

# Display result
print("Vehicle:", class_names[index])
print(f"Confidence: {pred[index] * 100:.2f}%")
