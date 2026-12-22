# Run this in Google Colab (TensorFlow and NumPy are already installed)
import json, urllib.request
import numpy as np
import tensorflow as tf

CLASSES = ["cat", "sun", "house", "tree", "fish", "car", "apple", "star", "clock", "umbrella"]
PER_CLASS = 6000
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"

X, y = [], []
for i, name in enumerate(CLASSES):
    print("downloading", name)
    urllib.request.urlretrieve(URL.format(name), name + ".npy")
    X.append(np.load(name + ".npy")[:PER_CLASS])
    y += [i] * PER_CLASS

X = np.concatenate(X).reshape(-1, 28, 28, 1).astype("float32") / 255
y = np.array(y)
order = np.random.permutation(len(X))
X, y = X[order], y[order]

L = tf.keras.layers
model = tf.keras.Sequential([
    tf.keras.Input((28, 28, 1)),
    L.Conv2D(16, 3, activation="relu"),
    L.MaxPooling2D(),
    L.Conv2D(32, 3, activation="relu"),
    L.MaxPooling2D(),
    L.Flatten(),
    L.Dense(64, activation="relu"),
    L.Dense(len(CLASSES), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X, y, epochs=6, batch_size=128, validation_split=0.1)

# Save the labels and weights so the browser can rebuild the model
with open("model.json", "w") as f:
    json.dump({"classes": CLASSES,
               "weights": [{"shape": list(w.shape), "data": w.flatten().tolist()}
                           for w in model.get_weights()]}, f)

from google.colab import files
files.download("model.json")
