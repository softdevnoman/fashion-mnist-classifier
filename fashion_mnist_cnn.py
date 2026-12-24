"""
Fashion-MNIST - CNN (convolutional) model on 4 classes.
Runs in Google Colab (paste into a cell or upload) or locally:
    pip install tensorflow
    python cnn_model.py

Change SELECTED_CLASSES below if your assignment specifies different classes.
Fashion-MNIST labels:
    0 T-shirt/top | 1 Trouser | 2 Pullover | 3 Dress    | 4 Coat
    5 Sandal      | 6 Shirt   | 7 Sneaker  | 8 Bag      | 9 Ankle boot
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist

# ----------------------------- Settings -----------------------------
SELECTED_CLASSES = [0, 1, 2, 3]          # T-shirt, Trouser, Pullover, Dress
EPOCHS = 10
BATCH_SIZE = 128
SEED = 42

ALL_CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
CLASS_NAMES = [ALL_CLASS_NAMES[c] for c in SELECTED_CLASSES]

tf.keras.utils.set_random_seed(SEED)

# ----------------------------- Load data -----------------------------
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
print(f"Full data: train {x_train.shape}, test {x_test.shape}")


def keep_selected(x, y):
    """Keep only the selected classes and remap labels to 0..3."""
    mask = np.isin(y, SELECTED_CLASSES)
    x, y = x[mask], y[mask]
    remap = {old: new for new, old in enumerate(SELECTED_CLASSES)}
    y = np.array([remap[label] for label in y])
    return x, y


x_train, y_train = keep_selected(x_train, y_train)
x_test, y_test = keep_selected(x_test, y_test)

# Normalize pixel values 0-255 -> 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# CNN needs a channel dimension: (28, 28) -> (28, 28, 1)
x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

print(f"Selected classes: {CLASS_NAMES}")
print(f"Filtered data:    train {x_train.shape}, test {x_test.shape}")
print(f"Train counts per class: {np.bincount(y_train)}")
print(f"Test  counts per class: {np.bincount(y_test)}")

# ----------------------------- CNN model -----------------------------
# Conv2D filters slide over the image and learn edges/shapes,
# MaxPooling shrinks the image while keeping the strongest features.
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),                    # 28x28 -> 14x14
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),                    # 14x14 -> 7x7
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(SELECTED_CLASSES), activation='softmax'),
], name='cnn_model')

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

print("\n" + "=" * 60)
print("CNN MODEL")
print("=" * 60)
model.summary()

# ----------------------------- Train -----------------------------
history = model.fit(
    x_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=2,
)

# ----------------------------- Test -----------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nCNN TEST accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)  loss {test_loss:.4f}")

pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
print("\nPer-class accuracy:")
for i, name in enumerate(CLASS_NAMES):
    mask = y_test == i
    acc = (pred[mask] == y_test[mask]).mean()
    print(f"  {name:12s} {acc:.4f}  ({mask.sum()} test images)")

cm = tf.math.confusion_matrix(y_test, pred).numpy()
print("\nConfusion matrix (rows=true, cols=predicted):")
print("            " + "  ".join(f"{n[:8]:>8s}" for n in CLASS_NAMES))
for i, name in enumerate(CLASS_NAMES):
    print(f"{name[:11]:11s} " + "  ".join(f"{v:8d}" for v in cm[i]))
