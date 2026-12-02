
import os
import json
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# ELEPHANT TYPE IDENTIFICATION
# CNN MODEL EVALUATION
# ==========================================

print("=" * 60)
print("ELEPHANT TYPE IDENTIFICATION - CNN EVALUATION")
print("=" * 60)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

MODEL_PATH = (
    r"C:\Users\Gayatri\PycharmProjects"
    r"\Elephant_Type_Identification"
    r"\Elephant_Type_Identification"
    r"\models\cnn_model.keras"
)

TEST_PATH = (
    r"C:\Users\Gayatri\PycharmProjects"
    r"\Elephant_Type_Identification"
    r"\Elephant_Type_Identification"
    r"\dataset\test"
)

OUTPUT_PATH = os.getcwd()

# ==========================================
# 2. CHECK FILES
# ==========================================

print("\nChecking CNN model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"CNN model not found: {MODEL_PATH}"
    )

if not os.path.isdir(TEST_PATH):
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_PATH}"
    )

print("CNN model found successfully!")
print("Test dataset found successfully!")

# ==========================================
# 3. LOAD TRAINED CNN MODEL
# ==========================================

print("\nLoading trained CNN model...")

model = load_model(MODEL_PATH)

print("CNN model loaded successfully!")

print("\nCNN MODEL SUMMARY")
model.summary()

# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

print("\nLoading test images...")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_data = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

class_names = list(test_data.class_indices.keys())

print("\nClasses:", class_names)
print("Total test images:", test_data.samples)

# ==========================================
# 5. CNN MODEL EVALUATION
# ==========================================

print("\nEvaluating CNN model...")

test_data.reset()

test_loss, test_accuracy = model.evaluate(
    test_data,
    verbose=1
)

print("\n" + "=" * 60)
print("CNN TEST RESULTS")
print("=" * 60)

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# ==========================================
# 6. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating CNN predictions...")

test_data.reset()

probabilities = model.predict(
    test_data,
    verbose=1
)

actual_labels = test_data.classes
predicted_labels = np.argmax(probabilities, axis=1)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(len(class_names)))
)

os.makedirs(
    os.path.join(OUTPUT_PATH, "graphs"),
    exist_ok=True
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Elephant CNN - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_PATH,
        "graphs",
        "cnn_confusion_matrix.png"
    ),
    dpi=300
)

plt.show()

# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

print("\n" + "=" * 60)
print("CNN CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

# ==========================================
# 9. SAVE EVALUATION RESULTS
# ==========================================

os.makedirs(
    os.path.join(OUTPUT_PATH, "results"),
    exist_ok=True
)

results = {
    "model": "Keras CNN",
    "test_images": int(test_data.samples),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy * 100),
    "classes": class_names,
    "classification_report": report
}

with open(
    os.path.join(
        OUTPUT_PATH,
        "results",
        "cnn_evaluation_results.json"
    ),
    "w"
) as file:
    json.dump(results, file, indent=4)

# ==========================================
# 10. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("CNN EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print("Confusion Matrix: graphs/cnn_confusion_matrix.png")
print("Evaluation Results: results/cnn_evaluation_results.json")

print("\nElephant CNN evaluation finished!")


