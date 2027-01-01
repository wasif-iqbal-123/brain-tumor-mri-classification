# Brain Tumor MRI Classification Using Transfer Learning

Comparative evaluation of three ImageNet-pretrained convolutional neural networks (**AlexNet**, **MobileNetV2**, and **GoogLeNet**) fine-tuned in PyTorch for 4-class brain MRI classification (`glioma`, `meningioma`, `notumor`, `pituitary`).

- **Author:** Wasif Iqbal (ID: `22321028`)
- **Context:** EEE385L Machine Learning Laboratory — collaborative team project *(collaborator and instructor names omitted for privacy)*

## Workflow

![Workflow Flowchart](images/workflow_flowchart.png)

## Dataset

This project uses the public **Kaggle Brain Tumor MRI Dataset** (7,200 total images across 4 balanced classes — 1,400 training images and 400 test images per class). The raw MRI images are excluded from this repository due to size.

![Class Distribution](images/class_distribution.png)

To run the notebook locally:
1. Download the Brain Tumor MRI Dataset from Kaggle and extract it so the folder structure is:
   ```text
   dataset/
     Training/{glioma, meningioma, notumor, pituitary}/
     Testing/{glioma, meningioma, notumor, pituitary}/
   ```
2. Install dependencies: `pip install torch torchvision scikit-learn pandas matplotlib seaborn jupyter`
3. Open and run `notebooks/brain_tumor_classification.ipynb`.

## Benchmark Results (6 Epochs, Mixed Precision on T4 GPU)

| Model | Input Size | Best Test Accuracy | Training Time | Best Class Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **GoogLeNet** | 224 × 224 | **85.19%** | **5.95 min** | 95.19% (`notumor`, `pituitary`) |
| **MobileNetV2** | 224 × 224 | 82.50% | 6.16 min | 95.19% (`pituitary`) |
| **AlexNet** | 227 × 227 | 79.88% | 19.61 min | 93.62% (`pituitary`) |

Per-class metrics (TP, TN, FP, FN, Accuracy, Precision, Recall, Specificity, F1-score, Misclassification Rate) are stored in [`results/`](results/).

### Class-Wise F1-Score Comparison (%)

| Class | AlexNet | MobileNetV2 | GoogLeNet |
| :--- | :---: | :---: | :---: |
| Glioma | 73.55 | 76.72 | **79.66** |
| Meningioma | 69.53 | 73.15 | **78.49** |
| No Tumor | 86.72 | 88.22 | **91.12** |
| Pituitary | 87.47 | 90.43 | **90.46** |

## Evaluation Plots

| Model | Accuracy Curve | Confusion Matrix |
| :--- | :---: | :---: |
| **GoogLeNet** | ![GoogLeNet Accuracy](images/metrics/googlenet_accuracy.png) | ![GoogLeNet Confusion Matrix](images/metrics/googlenet_confusion_matrix.png) |
| **MobileNetV2** | ![MobileNetV2 Accuracy](images/metrics/mobilenetv2_accuracy.png) | ![MobileNetV2 Confusion Matrix](images/metrics/mobilenetv2_confusion_matrix.png) |
| **AlexNet** | ![AlexNet Accuracy](images/metrics/alexnet_accuracy.png) | ![AlexNet Confusion Matrix](images/metrics/alexnet_confusion_matrix.png) |

## Repository Structure

```text
├── notebooks/
│   └── brain_tumor_classification.ipynb   # PyTorch training & evaluation pipeline
├── results/
│   ├── alexnet_classwise_results.csv
│   ├── googlenet_classwise_results.csv
│   └── mobilenetv2_classwise_results.csv
└── images/
    ├── workflow_flowchart.png
    ├── class_distribution.png
    └── metrics/                           # Accuracy, loss, and confusion matrices
```
