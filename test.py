
import json
import matplotlib.pyplot as plt
import numpy as np
from keras.models import load_model
from keras.utils import load_img, img_to_array


model = load_model("vehicle_model.keras")

with open("class_names.json") as f:
    class_names = json.load(f)


image = load_img("auto.jpg", target_size=(128, 128))


img_array = img_to_array(image)
img_array = np.expand_dims(img_array, axis=0)

# Predict
pred = model.predict(img_array, verbose=0)[0]
index = np.argmax(pred)

# Display result
print("vehicle:", class_names[index])
print(f"confidence: {pred[index] * 100:.2f}%")


plt.figure(figsize=(5, 5))
plt.imshow(image)
plt.title(f"{class_names[index]} - {pred[index]*100:.2f}%")
plt.axis("off")
plt.show()

plt.figure(figsize=(10, 5))
plt.bar(class_names, pred * 100)
plt.title("vehicle Classification")
plt.xlabel("vehicle Classes")
plt.ylabel("confidence (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 8))
plt.pie(
    pred,
    labels=class_names,
    startangle=90
)
plt.title("vehicle id probability")
plt.show()