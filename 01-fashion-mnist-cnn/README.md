# FashionMNIST Clothing Classifier (CNN, PyTorch)

Classifies 28×28 grayscale clothing images into 10 classes (T-shirt, trouser, sneaker…).

**Model:** Conv(16) → ReLU → MaxPool → Conv(32) → ReLU → MaxPool → Linear(10) · 20,490 parameters
**Training:** Adam (lr 0.001), CrossEntropyLoss, 5 epochs, batch size 64, Kaggle GPU
**Result:** 90.02% test accuracy

**Next:** BatchNorm, Dropout, data augmentation, CIFAR-10
