
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# ==========================================
# ELEPHANT TYPE IDENTIFICATION USING CNN
# ==========================================

print("=" * 60)
print("ELEPHANT TYPE IDENTIFICATION USING CNN")
print("=" * 60)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Computing Device:", device)

# Parameters
DATASET_PATH = "dataset"
IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001

# ==========================================
# 1. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

print("\nLoading Elephant Dataset...")

dataset = datasets.ImageFolder(
    root=DATASET_PATH,
    transform=transform
)

print("Classes:", dataset.classes)
print("Class Mapping:", dataset.class_to_idx)
print("Total Images:", len(dataset))

# Dataset splitting
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))

# ==========================================
# 2. CNN ARCHITECTURE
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
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = ElephantCNN().to(device)

print("\nCNN Architecture:")
print(model)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ==========================================
# 3. LIVE GRAPH INITIALIZATION
# ==========================================

os.makedirs("graphs", exist_ok=True)

plt.ion()

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("LIVE CNN TRAINING - ELEPHANT CLASSIFICATION")

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
epoch_numbers = []

# ==========================================
# 4. TRAINING FUNCTION
# ==========================================

def train_model():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        print(
            f"\rTraining Batch: {batch_index + 1}/{len(train_loader)}",
            end="",
            flush=True
        )

    epoch_loss = total_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 5. VALIDATION FUNCTION
# ==========================================

def validate_model():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = total_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ==========================================
# 6. LIVE GRAPH UPDATE FUNCTION
# ==========================================

def update_graphs():

    for ax in axes.flat:
        ax.clear()

    # Training loss
    axes[0, 0].plot(
        epoch_numbers, train_losses,
        marker="o", label="Training Loss"
    )
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Training accuracy
    axes[0, 1].plot(
        epoch_numbers, train_accuracies,
        marker="o", label="Training Accuracy"
    )
    axes[0, 1].set_title("Training Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Validation loss
    axes[1, 0].plot(
        epoch_numbers, val_losses,
        marker="o", label="Validation Loss"
    )
    axes[1, 0].set_title("Validation Loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Validation accuracy
    axes[1, 1].plot(
        epoch_numbers, val_accuracies,
        marker="o", label="Validation Accuracy"
    )
    axes[1, 1].set_title("Validation Accuracy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy (%)")
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.5)


# ==========================================
# 7. CNN TRAINING
# ==========================================

print("\nStarting CNN Training...")
print("=" * 60)

for epoch in range(EPOCHS):

    print(f"\nEPOCH {epoch + 1}/{EPOCHS}")

    train_loss, train_accuracy = train_model()

    val_loss, val_accuracy = validate_model()

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    epoch_numbers.append(epoch + 1)

    print("\nTraining Loss:", round(train_loss, 4))
    print("Training Accuracy:", round(train_accuracy, 2), "%")
    print("Validation Loss:", round(val_loss, 4))
    print("Validation Accuracy:", round(val_accuracy, 2), "%")

    # Update live graphs
    update_graphs()

    # Save updated graph
    fig.savefig("graphs/cnn_live_training.png")

    # Save latest results
    np.savez(
        "cnn_results.npz",
        train_losses=train_losses,
        val_losses=val_losses,
        train_accuracies=train_accuracies,
        val_accuracies=val_accuracies
    )

# ==========================================
# 8. SAVE CNN MODEL
# ==========================================

torch.save(
    model.state_dict(),
    "cnn_model.pth"
)

# Save final JSON results
with open("cnn_results.json", "w") as file:

    json.dump({
        "classes": dataset.classes,
        "epochs": EPOCHS,
        "training_accuracy": train_accuracies,
        "validation_accuracy": val_accuracies,
        "training_loss": train_losses,
        "validation_loss": val_losses
    }, file, indent=4)

# ==========================================
# 9. FINAL OUTPUT
# ==========================================

plt.ioff()
plt.show()

print("\n" + "=" * 60)
print("CNN TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("Final Training Accuracy:",
      round(train_accuracies[-1], 2), "%")

print("Final Validation Accuracy:",
      round(val_accuracies[-1], 2), "%")

print("\nGenerated Files:")
print("1. cnn_model.pth")
print("2. cnn_results.npz")
print("3. cnn_results.json")
print("4. graphs/cnn_live_training.png")

print("\nElephant CNN Training Finished!")
