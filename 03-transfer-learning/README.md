# Transfer Learning: Pretrained ResNet-18 on CIFAR-10 (PyTorch)

Adapts a ResNet-18 pretrained on ImageNet to CIFAR-10's 10 classes, and compares it with the from-scratch CNNs in [02-cifar10-cnn](../02-cifar10-cnn).

| Model | How it was trained | Test accuracy |
|---|---|---|
| From scratch (best of 02) | random start, all layers learn | 71.1% |
| Frozen ResNet-18 | ImageNet layers locked, only the new 10-class layer learns (2 epochs) | 77.9% |
| Fine-tuned ResNet-18 | all layers learn with a small learning rate (3 epochs) | **94.4%** |

**Also inside:** a residual block (skip connection) written from scratch.

**What I learned**
- Starting from ImageNet knowledge beats training from scratch by over 20 points.
- Fine-tuning beats freezing because the conv layers can adapt from big, sharp ImageNet photos to tiny 32×32 CIFAR photos.

**Setup:** images resized to 224×224 and normalised with ImageNet mean/std · Adam (1e-3 frozen, 1e-4 fine-tuned) · batch size 128 · Kaggle GPU (T4)
