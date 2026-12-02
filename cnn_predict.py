
import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tkinter import Tk, filedialog

# ==========================================
# ELEPHANT CNN IMAGE PREDICTION
# ==========================================

print("=" * 60)
print("ELEPHANT CNN - IMAGE PREDICTION")
print("=" * 60)

MODEL_PATH = (
    r"C:\Users\Gayatri\PycharmProjects"
    r"\Elephant_Type_Identification"
    r"\Elephant_Type_Identification"
    r"\models\cnn_model.keras"
)

CLASS_NAMES = ["African", "Asian"]
IMAGE_SIZE = (128, 128)

# ==========================================
# 1. LOAD CNN MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("CNN model not found: " + MODEL_PATH)

print("\nLoading CNN model...")

model = load_model(MODEL_PATH)

print("CNN model loaded successfully!")
print("Model output shape:", model.output_shape)

# ==========================================
# 2. SELECT IMAGE
# ==========================================

print("\nSelect an elephant image.")

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Elephant Image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp")
    ]
)

root.destroy()

if not image_path:
    print("No image selected.")
    raise SystemExit

print("\nSelected image:", os.path.basename(image_path))

# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

img = image.load_img(
    image_path,
    target_size=IMAGE_SIZE
)

img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ==========================================
# 4. CNN PREDICTION
# ==========================================

print("\nPredicting elephant type...")

prediction = model.predict(img_array, verbose=0)

print("\nRaw CNN output:", prediction)
print("Prediction shape:", prediction.shape)

# ==========================================
# 5. HANDLE BINARY OUTPUT
# ==========================================

output_count = prediction.shape[-1]

if output_count == 1:

    # Single sigmoid output
    probability = float(prediction[0][0])

    # Assumption: output 0 = African, output 1 = Asian
    probabilities = [
        1.0 - probability,
        probability
    ]

elif output_count == 2:

    # Two-class softmax output
    probabilities = prediction[0].astype(float)

else:
    raise ValueError(
        f"Unsupported CNN output count: {output_count}. "
        "This code expects one or two outputs."
    )

predicted_index = int(np.argmax(probabilities))
predicted_class = CLASS_NAMES[predicted_index]

confidence = probabilities[predicted_index] * 100

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 60)
print("CNN PREDICTION RESULT")
print("=" * 60)

print("Elephant Type:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

print("\nClass Probabilities:")

for index, class_name in enumerate(CLASS_NAMES):
    print(
        f"{class_name}: "
        f"{probabilities[index] * 100:.2f}%"
    )

# ==========================================
# 7. DISPLAY IMAGE AND RESULT
# ==========================================

plt.figure(figsize=(8, 6))

plt.imshow(img)

plt.title(
    f"Predicted: {predicted_class}\n"
    f"Confidence: {confidence:.2f}%"
)

plt.axis("off")
plt.tight_layout()
plt.show()

print("\nCNN image prediction completed!")

