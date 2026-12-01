
import matplotlib.pyplot as plt
import os

# Create graph folder
os.makedirs("graphs", exist_ok=True)

# =====================================
# GRAPH 1: CNN ACCURACY
# =====================================

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"],
         label="Training Accuracy")

plt.plot(history.history["val_accuracy"],
         label="Validation Accuracy")

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("graphs/cnn_accuracy.png")
plt.show()

# =====================================
# GRAPH 2: CNN LOSS
# =====================================

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"],
         label="Training Loss")

plt.plot(history.history["val_loss"],
         label="Validation Loss")

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("graphs/cnn_loss.png")
plt.show()

# =====================================
# GRAPH 3: CNN TEST ACCURACY
# =====================================

plt.figure(figsize=(6, 5))

plt.bar(["CNN"], [test_accuracy * 100])

plt.title("CNN Test Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y")

plt.savefig("graphs/cnn_test_accuracy.png")
plt.show()

print("All CNN graphs saved successfully!")

