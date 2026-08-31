# Facial Expression Recognition (FER) Challenge

## Competition Overview
Welcome to the **Facial Expression Recognition Challenge**! The goal of this computer vision hackathon is to classify human facial images (48x48 grayscale) into **7 distinct emotion categories**.

Facial expression analysis is crucial in affective computing, human-computer interaction, mental wellness monitoring, and autonomous driver attentiveness.

---

## Dataset Structure
The dataset contains **35,887 total face crops**:

- **`train/`**: **28,709 images** for model training and validation.
- **`test/`**: **7,178 images** for hidden leaderboard evaluation.
- **`train.csv`**: Maps each training image `id` to its corresponding emotion `label`.
- **`test.csv`**: Contains the `id` of test images to be predicted.
- **`sample_submission.csv`**: A template submission file showing expected submission format.

### Target Classes (7 categories)
`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`

---

## Evaluation Metric
Submissions are evaluated on **Categorical Accuracy** and **Macro F1-Score**:

$$\text{Macro F1} = \frac{1}{N}\sum_{i=1}^{N} F1_i$$

---

## Submission Format
Your submission file must be a CSV matching `sample_submission.csv`:

```csv
id,label
test_00001.jpg,happy
test_00002.jpg,neutral
test_00003.jpg,sad
...
```

---

## Baseline Starter Tips
1. Train custom CNN architectures (VGG-style, ResNet18/34/50, MobileNetV3) or Vision Transformers.
2. Apply real-time data augmentations: Random Crop, Random Horizontal Flip, Rotation (+/- 10 deg), Color/Brightness Jitter.
3. Address class imbalance (e.g. `disgust` has fewer samples than `happy`) using class-weighted Cross-Entropy loss or Focal Loss.
