
# =====================================================
# CNN IMPLEMENTATION
# ELEPHANT TYPE IDENTIFICATION
# =====================================================

import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from PIL import Image

# -----------------------------------------------------
# 1. DATASET PATHS
# -----------------------------------------------------

BASE_DIR = r"C:\Users\Gayatri\PycharmProjects\Elephant_CNN\dataset"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")

# -----------------------------------------------------
# 2. PARAMETERS
# -----------------------------------------------------

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

os.makedirs("graphs", exist_ok=True)

print("\n======================================")
print("   ELEPHANT TYPE IDENTIFICATION")
print("       CNN IMPLEMENTATION")
print("======================================")

print("\nLoading Elephant Dataset...")

# -----------------------------------------------------
# 3. LOAD TRAINING DATASET
# -----------------------------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=42,
    shuffle=True
)

# -----------------------------------------------------
# 4. LOAD VALIDATION DATASET
# -----------------------------------------------------

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=42,
    shuffle=True
)

# -----------------------------------------------------
# 5. LOAD TEST DATASET
# -----------------------------------------------------

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("\nClass Names:", train_dataset.class_names if hasattr(train_dataset, "class_names") else ["African", "Asian"])

# -----------------------------------------------------
# 6. NORMALIZE IMAGES
# -----------------------------------------------------

normalization_layer = layers.Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

validation_dataset = validation_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

test_dataset = test_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

# -----------------------------------------------------
# 7. BUILD CNN MODEL
# -----------------------------------------------------

cnn_model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

# -----------------------------------------------------
# 8. COMPILE CNN MODEL
# -----------------------------------------------------

cnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN MODEL ARCHITECTURE")

cnn_model.summary()

# -----------------------------------------------------
# 9. TRAIN CNN MODEL
# -----------------------------------------------------

print("\nTraining CNN Model...")

history = cnn_model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=validation_dataset
)

# -----------------------------------------------------
# 10. SAVE TRAINING HISTORY
# -----------------------------------------------------

np.savez(
    "graphs/cnn_history.npz",
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"],
    loss=history.history["loss"],
    val_loss=history.history["val_loss"]
)

# -----------------------------------------------------
# 11. CNN ACCURACY GRAPH
# -----------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("graphs/cnn_accuracy.png")
plt.close()

# -----------------------------------------------------
# 12. CNN LOSS GRAPH
# -----------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("graphs/cnn_loss.png")
plt.close()

# -----------------------------------------------------
# 13. EVALUATE CNN MODEL
# -----------------------------------------------------

print("\nEvaluating CNN Model...")

loss, accuracy = cnn_model.evaluate(test_dataset)

print("\n========== CNN RESULTS ==========")

print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------------------------------
# 14. CONFUSION MATRIX
# -----------------------------------------------------

y_true = np.concatenate([
    labels.numpy().reshape(-1)
    for _, labels in test_dataset
]).astype(int)

y_pred_prob = cnn_model.predict(
    test_dataset,
    verbose=0
)

y_pred = (
    y_pred_prob.reshape(-1) >= 0.5
).astype(int)

cm = tf.math.confusion_matrix(
    y_true,
    y_pred,
    num_classes=2
).numpy()

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks([0, 1], ["African", "Asian"])
plt.yticks([0, 1], ["African", "Asian"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=12
        )

plt.colorbar()
plt.tight_layout()

plt.savefig("graphs/cnn_confusion_matrix.png")
plt.close()

# -----------------------------------------------------
# 15. SAVE CNN MODEL
# -----------------------------------------------------

cnn_model.save("cnn_implementation.keras")

print("\nCNN Model Saved Successfully!")

# -----------------------------------------------------
# 16. FINAL OUTPUT
# -----------------------------------------------------

print("\n======================================")
print("       CNN TRAINING COMPLETED")
print("======================================")

print("\nGENERATED OUTPUT FILES:")

print("1. graphs/cnn_accuracy.png")
print("2. graphs/cnn_loss.png")
print("3. graphs/cnn_confusion_matrix.png")
print("4. graphs/cnn_history.npz")
print("5. cnn_implementation.keras")

print("\nAll CNN outputs generated successfully!")

# -----------------------------------------------------
# 17. DISPLAY CNN GRAPHS
# -----------------------------------------------------

for graph in [
    "cnn_accuracy.png",
    "cnn_loss.png",
    "cnn_confusion_matrix.png"
]:
    graph_path = os.path.join("graphs", graph)

    if os.path.exists(graph_path):
        img = Image.open(graph_path)
        img.show()

