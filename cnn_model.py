
import os
import time
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CNN LIVE GRAPH VISUALIZATION
# ==========================================

print("=" * 55)
print("ELEPHANT CNN - LIVE GRAPH VISUALIZATION")
print("=" * 55)

os.makedirs("graphs", exist_ok=True)

RESULT_FILE = "cnn_results.npz"

if not os.path.exists(RESULT_FILE):
    print("ERROR: cnn_results.npz not found!")
    print("Run your CNN training program first.")
    raise SystemExit

results = np.load(RESULT_FILE)

train_losses = results["train_losses"]
val_losses = results["val_losses"]
train_accuracies = results["train_accuracies"]
val_accuracies = results["val_accuracies"]

epochs = range(1, len(train_losses) + 1)

# Interactive graph window
plt.ion()

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("ELEPHANT TYPE IDENTIFICATION - CNN RESULTS")

# GRAPH 1: Training and Validation Accuracy
axes[0, 0].plot(epochs, train_accuracies, marker="o",
                label="Training Accuracy")
axes[0, 0].plot(epochs, val_accuracies, marker="o",
                label="Validation Accuracy")
axes[0, 0].set_title("CNN Accuracy")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Accuracy (%)")
axes[0, 0].legend()
axes[0, 0].grid(True)

# GRAPH 2: Training and Validation Loss
axes[0, 1].plot(epochs, train_losses, marker="o",
                label="Training Loss")
axes[0, 1].plot(epochs, val_losses, marker="o",
                label="Validation Loss")
axes[0, 1].set_title("CNN Loss")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Loss")
axes[0, 1].legend()
axes[0, 1].grid(True)

# GRAPH 3: Final Training vs Validation Accuracy
axes[1, 0].bar(
    ["Training", "Validation"],
    [train_accuracies[-1], val_accuracies[-1]]
)
axes[1, 0].set_title("Final Accuracy Comparison")
axes[1, 0].set_ylabel("Accuracy (%)")
axes[1, 0].set_ylim(0, 100)
axes[1, 0].grid(axis="y")

# GRAPH 4: Final Training vs Validation Loss
axes[1, 1].bar(
    ["Training", "Validation"],
    [train_losses[-1], val_losses[-1]]
)
axes[1, 1].set_title("Final Loss Comparison")
axes[1, 1].set_ylabel("Loss")
axes[1, 1].grid(axis="y")

plt.tight_layout()

# Save combined graph
plt.savefig("graphs/cnn_combined_graphs.png")

plt.show(block=True)

print("\nCNN GRAPH GENERATION COMPLETED!")
print("Saved: graphs/cnn_combined_graphs.png")


