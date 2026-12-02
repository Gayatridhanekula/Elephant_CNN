
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import transforms
from PIL import Image
from tkinter import Tk, filedialog

# ==========================================
# ELEPHANT TYPE IDENTIFICATION
# CNN IMAGE PREDICTION USING PYTORCH
# ==========================================

print("=" * 60)
print("ELEPHANT TYPE IDENTIFICATION - CNN PREDICTION")
print("=" * 60)

MODEL_PATH = "models/pytorch_cnn_model.pth"
DEVICE = torch.device("cpu")

IMAGE_SIZE = 128

# ==========================================
# 1. CHECK MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained CNN model not found. Run cnn_model.py first."
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

classes = checkpoint["classes"]
IMAGE_SIZE = checkpoint["image_size"]

print("CNN model loaded successfully.")
print("Classes:", classes)

# ==========================================
# 2. DEFINE CNN ARCHITECTURE
# ==========================================

class ElephantCNN(nn.Module):

    def __init__(self):
        super(ElephantCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, len(classes))
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = ElephantCNN().to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("CNN architecture loaded successfully.")

# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# ==========================================
# 4. SELECT ELEPHANT IMAGE
# ==========================================

root = Tk()
root.withdraw()

print("\nSelect an elephant image from your computer.")

image_path = filedialog.askopenfilename(
    title="Select Elephant Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png *.bmp")
    ]
)

root.destroy()

if not image_path:
    print("No image selected. Prediction cancelled.")
    raise SystemExit

# ==========================================
# 5. CNN PREDICTION
# ==========================================

image = Image.open(image_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0)

with torch.no_grad():

    output = model(input_tensor)

    probabilities = torch.softmax(output, dim=1)[0]

    confidence, predicted_index = torch.max(
        probabilities, dim=0
    )

predicted_class = classes[predicted_index.item()]
confidence_value = confidence.item() * 100

print("\n" + "=" * 60)
print("CNN PREDICTION RESULT")
print("=" * 60)

print("Selected Image:", os.path.basename(image_path))
print("Predicted Elephant Type:", predicted_class)
print(f"Prediction Confidence: {confidence_value:.2f}%")

print("\nClass Probabilities:")

for index, class_name in enumerate(classes):
    print(
        f"{class_name}: "
        f"{probabilities[index].item() * 100:.2f}%"
    )

# ==========================================
# 6. DISPLAY LIVE PREDICTION OUTPUT
# ==========================================

plt.figure(figsize=(7, 6))

plt.imshow(image)
plt.title(
    f"Predicted: {predicted_class}\n"
    f"Confidence: {confidence_value:.2f}%"
)

plt.axis("off")
plt.tight_layout()
plt.show()

print("\nCNN prediction completed successfully!")
