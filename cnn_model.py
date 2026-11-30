
import tensorflow as tf
import json
import os

from preprocess import train_ds, val_ds, test_ds

print("\n====================================")
print("ELEPHANT TYPE IDENTIFICATION - CNN")
print("====================================")

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Build CNN model
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    # Normalize image pixels
    tf.keras.layers.Rescaling(1.0 / 255),

    # First convolution block
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolution block
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Third convolution block
    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Classification layers
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    # Output: African or Asian
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile CNN
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN MODEL ARCHITECTURE:")
model.summary()

# Stop early if validation loss does not improve
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train CNN
print("\nStarting CNN Training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[early_stopping]
)

# Evaluate CNN
print("\nEvaluating CNN Model...")

test_loss, test_accuracy = model.evaluate(test_ds)

# Save model
model.save("models/cnn_model.keras")

# Save results
results = {
    "model": "Convolutional Neural Network",
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "epochs_completed": len(history.history["loss"]),
    "classes": ["African", "Asian"]
}

with open("results/cnn_results.json", "w") as file:
    json.dump(results, file, indent=4)

# Display results
print("\n====================================")
print("CNN TRAINING COMPLETED")
print("====================================")

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

print("\nModel saved: models/cnn_model.keras")
print("Results saved: results/cnn_results.json")

print("\nCNN model executed successfully!")
