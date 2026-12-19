# 04 · Waste Classifier with Transfer Learning (TrashNet)

Sorts photos of garbage into 6 recycling classes: cardboard, glass, metal, paper, plastic and trash, using a pretrained ResNet-18 in PyTorch.

**Data:** TrashNet, 2,527 photos. Stratified 70 / 15 / 15 split: 1,766 train, 377 validation, 384 test.

## Results
| Experiment | Trainable params | Val acc | Test acc |
|---|---|---|---|
| Frozen ResNet-18 (only the new last layer learns) | 3,078 | 76.7% | 76.3% |
| Fine-tune last block (layer4) + augmentation | 8.4M | 90.7% | **88.0%** |

Fine-tuning `layer4` with a small learning rate (1e-4), a faster one for the new head (1e-3) and augmentation (random crop, flip, colour jitter) added **+11.7 points**.

## Per-class results (test set)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| cardboard | 0.862 | 0.918 | 0.889 |
| glass | 0.861 | 0.816 | 0.838 |
| metal | 0.843 | 0.952 | 0.894 |
| paper | 0.911 | 0.911 | 0.911 |
| plastic | 0.921 | 0.795 | 0.853 |
| trash | 0.875 | 0.955 | 0.913 |

![Confusion matrix](confusion_matrix.png)

## What the mistakes taught me
- The most common mistake is **glass → metal** (9 of 76 glass photos). Bottles photographed **from the top or bottom** show a round rim or base that looks like a can.
- **Clear or frosted glass** gets confused with **plastic** (5 glass → plastic, 7 plastic → glass).
- **Printed cardboard boxes** are mistaken for **paper**, and paper for cardboard (8 cases).
- **Overfitting:** training accuracy reached 99.4% while validation stayed around 90%. I kept the weights from the best validation epoch (epoch 4).

![20 wrong predictions](wrong_predictions.png)

## Next steps
- Grad-CAM heatmaps to see which part of the photo the model looks at
- A Gradio demo: upload a photo and get a prediction

**Tools:** PyTorch, torchvision, scikit-learn, Kaggle GPU (T4)
