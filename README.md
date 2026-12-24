# Fashion-MNIST Classifier

A TensorFlow/Keras image-classification project comparing two neural-network approaches on four Fashion-MNIST clothing classes:

1. A **Dense (fully connected) neural network** that flattens each image into 784 pixel values.
2. A **Convolutional Neural Network (CNN)** that learns visual features such as edges, shapes, and clothing patterns while preserving the image structure.

Both models use the same selected classes, training settings, and test set, making the comparison direct.

## Results

| Model | Training accuracy | Validation accuracy | Test accuracy |
| --- | ---: | ---: | ---: |
| Dense neural network | 96.99% | 95.17% | 94.98% |
| CNN | 97.85% | 96.88% | **96.55%** |

The CNN performed **1.57 percentage points better** on the 4,000-image test set. That is roughly 138 incorrect CNN predictions compared with about 201 incorrect Dense-model predictions.

Exact scores can vary slightly between runs and hardware, even with the random seed set in the scripts.

## Dataset and selected classes

Fashion-MNIST contains 70,000 grayscale clothing images. Each image is 28×28 pixels:

- Full training set: 60,000 images
- Full test set: 10,000 images
- Full number of classes: 10

This project selects four classes:

| Original label | Class |
| ---: | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |

After filtering, the project uses:

- **24,000 training images** — 6,000 per selected class
- **4,000 test images** — 1,000 per selected class

The original labels are remapped to `0`, `1`, `2`, and `3` for training. Pixel values are normalized from the original `0–255` range to `0–1`.

The dataset is downloaded automatically by Keras when either script runs, so no dataset files are stored in this repository.

## Training setup

Both scripts use:

- Epochs: **10**
- Batch size: **128**
- Validation split: **10% of the filtered training data**
- Optimizer: **Adam**
- Loss: **Sparse categorical cross-entropy**
- Metric: **Accuracy**
- Random seed: **42**

Each script prints the dataset shapes, class counts, model summary, training progress, test accuracy, per-class accuracy, and a confusion matrix.

## Models

### Dense neural network

File: `fashion_mnist_dense.py`

Architecture:

```text
Input: 28×28 grayscale image
Flatten: 28×28 → 784
Dense: 128 units, ReLU
Dense: 64 units, ReLU
Output: 4 units, Softmax
```

Total trainable parameters: **108,996**

The Dense model treats the image as a flat list of pixels. It can learn useful pixel patterns, but flattening removes the direct two-dimensional relationship between neighbouring pixels.

### Convolutional Neural Network

File: `fashion_mnist_cnn.py`

Architecture:

```text
Input: 28×28×1 grayscale image
Conv2D: 32 filters, 3×3, ReLU, same padding
MaxPooling2D: 2×2       → 14×14
Conv2D: 64 filters, 3×3, ReLU, same padding
MaxPooling2D: 2×2       → 7×7
Flatten
Dense: 128 units, ReLU
Dropout: 0.3
Output: 4 units, Softmax
```

Total trainable parameters: **420,868**

The convolutional filters slide across the image and learn local visual features. Pooling reduces the image size while retaining strong features, and dropout helps reduce overfitting.

## Why the CNN performs better

The CNN has an advantage because clothing recognition depends on spatial structure: sleeves, necklines, trouser legs, outlines, textures, and the relative position of image features.

- The Dense model sees 784 separate pixel values after flattening.
- The CNN sees local patches and learns edge, shape, and pattern detectors.
- Pooling gives the CNN some tolerance to small shifts in position.
- Dropout improves generalization by randomly disabling some dense-layer units during training.

This allows the CNN to recognize clothing shapes more effectively than the fully connected model.

## Setup

Clone the repository and enter the project folder:

```bash
git clone https://github.com/softdevnoman/fashion-mnist-classifier.git
cd fashion-mnist-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install tensorflow numpy
```

The scripts can also run in Google Colab, where TensorFlow is normally available without a separate installation.

## Usage

Train and evaluate the Dense model:

```bash
python fashion_mnist_dense.py
```

Train and evaluate the CNN:

```bash
python fashion_mnist_cnn.py
```

On the first run, Keras downloads the Fashion-MNIST dataset automatically. Later runs use the cached dataset.

## Changing the classes

The selected classes are controlled near the top of each script:

```python
SELECTED_CLASSES = [0, 1, 2, 3]
```

Fashion-MNIST labels are:

| Label | Class |
| ---: | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

Changing `SELECTED_CLASSES` changes the filtered dataset and the number of output units automatically.

## Project structure

```text
fashion-mnist-classifier/
├── fashion_mnist_dense.py
└── fashion_mnist_cnn.py
```

## Limitations and possible improvements

- The project classifies only four of the ten Fashion-MNIST classes.
- Images are small, grayscale, and already centred; performance on real clothing photographs would be much lower without a larger and more varied dataset.
- No data augmentation is used.
- Training runs for a fixed 10 epochs without early stopping, learning-rate scheduling, or model checkpointing.
- The validation set is created with Keras `validation_split`, rather than an explicitly stratified train/validation split.
- Trained model weights are not saved, so each run retrains the model from the beginning.
- The scripts print metrics and confusion matrices but do not save plots or prediction files.
- The example filenames inside the script docstrings refer to `dense_model.py` and `cnn_model.py`; the actual repository filenames are `fashion_mnist_dense.py` and `fashion_mnist_cnn.py`.
- Future improvements could include all ten classes, image augmentation, batch normalization, deeper convolutional blocks, hyperparameter tuning, saved models, training-history plots, and prediction on custom clothing images.
