import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# --- Load your local dataset ---
df = pd.read_csv("titanic_dataset.csv")

# If column names differ, adjust these
cols = ["survived", "pclass","name", "sex", "age", "sibsp", "parch", "ticket", "fare"]
df = df[cols].dropna()

# Convert Sex to numeric
df["sex"] = df["sex"].map({"male": 0, "female": 1})

# Features & labels
X = df[["pclass", "sex", "age", "sibsp", "parch", "fare"]].values
y = df["survived"].values

# Normalize Age & Fare
scaler = StandardScaler()
X[:, [2, 5]] = scaler.fit_transform(X[:, [2, 5]])

# --- Build model ---
model = keras.Sequential([
    layers.Input(shape=(6,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(2, activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# --- Train model & keep history ---
history = model.fit(
    X, y,
    epochs=20,
    batch_size=16,
    validation_split=0.2,
    verbose=2
)

# --- Plot training curves ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training accuracy')
plt.plot(history.history['val_accuracy'], label='Validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Accuracy')
plt.legend()

plt.show()

# --- Example predictions ---
# "pclass", "sex", "age", "sibsp", "parch", "fare"
# sibsp = siblings or spouses
# parch = parents or children
dicaprio = [3, 0, 20, 0, 0, 8.05]
winslet  = [1, 1, 17, 1, 1, 100.0]
kai      = [3, 0, 14, 1, 2, 7.25] 
kaleigh  = [1, 1, 13, 0, 2, 100.0]  

examples = np.array([dicaprio, winslet, kai, kaleigh], dtype=float)
examples[:, [2, 5]] = scaler.transform(examples[:, [2, 5]])

preds = model.predict(examples)
print("\nPredictions [died, survived]:")
for person, pred in zip(["Dicaprio", "Winslet", "Kai", "Kaleigh"], preds):
    print(f"{person}: {pred} → survived? {np.argmax(pred)}")
