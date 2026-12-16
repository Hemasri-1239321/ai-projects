# CIFAR-10 Image Classifier: Overfitting and How to Fix It (CNN, PyTorch)

Classifies 32×32 colour images into 10 classes (airplane, car, bird, cat…).

| Model | What it is | Params | Test accuracy |
|---|---|---|---|
| A: SmallCNN | Conv(16) → Conv(32) → Linear | 25,578 | 66.2% |
| B: BigCNN | VGG-style (conv, conv, pool) ×2 → Linear(256) → Linear(10) | 1,116,970 | 71.1% |
| C: BetterCNN | B + BatchNorm + Dropout + data augmentation | 1,117,354 | 71.0% |

**What I learned**
- B overfits: validation loss is lowest at epoch 5 (0.81), then rises to 1.76 while train accuracy reaches 97%.
- C closes the train/validation gap (validation loss stays around 0.8). It learns more slowly, so it needs more epochs to pull ahead.

**Training:** Adam (lr 0.001), CrossEntropyLoss, batch size 64, 45,000 train / 5,000 validation, 15 epochs (A: 10), Kaggle GPU (T4)

**Next:** [03-transfer-learning](../03-transfer-learning): pretrained ResNet-18 reaches 94.4%
