
# CNN Implementation
# Elephant Type Identification

import tensorflow as tf
from tensorflow.keras import layers, models

# Dataset paths
TRAIN_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\train"
TEST_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\test"

# Parameters
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

print("Loading Elephant Dataset...")

# Load training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True
)

# Load testing dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Normalize images
normalization_layer = layers.Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

test_dataset = test_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

# Build CNN model
cnn_model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # First convolution block
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Second convolution block
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Third convolution block
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Classification layers
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

# Compile CNN
cnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
print("\nCNN MODEL ARCHITECTURE")
cnn_model.summary()

# Train CNN
print("\nTraining CNN Model...")

history = cnn_model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=test_dataset
)

# Evaluate CNN
print("\nEvaluating CNN Model...")

loss, accuracy = cnn_model.evaluate(test_dataset)

# Display results
print("\n========== CNN RESULTS ==========")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Save model
cnn_model.save("cnn_implementation.keras")

print("\nCNN Model Saved Successfully!")
