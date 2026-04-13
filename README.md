# Overlapping Digits Classification

This repository contains baseline models and PyTorch training / inference pipelines for a Kaggle-style image classification task where each image contains two overlapping digits.

## Task Summary

- Allowed digits: `0, 2, 3, 5, 7, 9`
- Each sample contains an unordered pair of two distinct digits
- Total classes: `15`
- Dataset file: `data.npz`

Label mapping:

```python
{
    (0, 2): 0,
    (0, 3): 1,
    (0, 5): 2,
    (0, 7): 3,
    (0, 9): 4,
    (2, 3): 5,
    (2, 5): 6,
    (2, 7): 7,
    (2, 9): 8,
    (3, 5): 9,
    (3, 7): 10,
    (3, 9): 11,
    (5, 7): 12,
    (5, 9): 13,
    (7, 9): 14,
}
```

## Repository Contents

### Deep Learning

- [`train_overlap_digits_resnet34.py`](/home/zy/code/ECE5200_Image_recognition/train_overlap_digits_resnet34.py)
  - Main PyTorch training script
  - Uses a modified `ResNet34` backbone for `1x28x28` grayscale input
  - Supports different random seeds
  - Saves the best checkpoint by validation accuracy

- [`train_overlap_digits_resnet34_tta.py`](/home/zy/code/ECE5200_Image_recognition/train_overlap_digits_resnet34_tta.py)
  - Runs inference with TTA
  - TTA includes:
    - identity
    - left / right translation
    - up / down translation
    - `+5°` / `-5°` rotations

- [`ensemble_resnet34_three_softmax.py`](/home/zy/code/ECE5200_Image_recognition/ensemble_resnet34_three_softmax.py)
  - 3-seed softmax ensemble

- [`ensemble_resnet34_five_geom.py`](/home/zy/code/ECE5200_Image_recognition/ensemble_resnet34_five_geom.py)
  - 5-seed geometric-mean ensemble

- [`ensemble_resnet34_sevenseed_geom.py`](/home/zy/code/ECE5200_Image_recognition/ensemble_resnet34_sevenseed_geom.py)
  - 7-seed geometric-mean ensemble

- [`run_resnet34_multiseed.sh`](/home/zy/code/ECE5200_Image_recognition/run_resnet34_multiseed.sh)
  - Helper shell script for multi-seed training

### Classical Baselines

- [`naive_bayes_baseline.py`](/home/zy/code/ECE5200_Image_recognition/naive_bayes_baseline.py)
  - `sklearn.naive_bayes.MultinomialNB`

- [`softmax_regression_baseline.py`](/home/zy/code/ECE5200_Image_recognition/softmax_regression_baseline.py)
  - `sklearn.linear_model.LogisticRegression`
  - Multinomial softmax regression

- [`kernel_svm_baseline.py`](/home/zy/code/ECE5200_Image_recognition/kernel_svm_baseline.py)
  - `StandardScaler + PCA + RBF SVM`

### Data / Outputs

- [`data.npz`](/home/zy/code/ECE5200_Image_recognition/data.npz)
- `best_model_resnet34_seed*.pt`
- `submission_*.csv`

## Data Processing

All scripts are written to be robust to the structure of `data.npz`.

Shared preprocessing logic:

- infer which array is:
  - training images
  - training labels
  - test images
- support labels in one of these formats:
  - integer class ids `0-14`
  - one-hot `15`-class labels
  - digit-pair labels
- reshape flattened images automatically when needed
- normalize pixel values from `0-255` to `0-1`
- split training data into train / validation sets with stratified sampling

For the PyTorch pipeline:

- input is converted to grayscale tensors of shape `1 x 28 x 28`
- per-split mean / std normalization is applied
- light affine augmentation is used during training

## Model Design

### ResNet34 Pipeline

The deep learning solution is built with `PyTorch` and `torchvision`.

Main design choices:

- backbone: `ResNet34`
- first convolution changed to accept `1` input channel
- first conv reduced to `3x3, stride=1` for small images
- initial max-pooling removed
- dropout added before final classifier
- output layer predicts `15` classes directly

Training setup:

- optimizer: `AdamW`
- scheduler: `CosineAnnealingLR`
- mixed precision on CUDA
- best-checkpoint saving by validation accuracy
- light augmentation only

## Baseline Methods

Three traditional baselines are included:

1. `Naive Bayes`
   - Uses flattened pixel vectors
   - Fastest baseline

2. `Softmax Regression`
   - Multinomial logistic regression
   - Stronger than Naive Bayes, still linear

3. `Kernel SVM`
   - Uses `StandardScaler + PCA + RBF kernel SVM`
   - More expressive, but slower than the other baselines

Observed validation accuracies from previous runs:

- `Naive Bayes`: `0.6252`
- `Softmax Regression`: `0.7353`
- `Kernel SVM`: `0.7871`

## Multi-Seed Training

The repository currently contains multiple trained `ResNet34` checkpoints:

- `seed42`
- `seed2024`
- `seed3407`
- `seed1337`
- `seed8888`
- `seed5151`
- `seed9090`

These were used for TTA inference and geometric / softmax-style ensemble experiments.

## How To Run

### 1. Train one ResNet34 model

```bash
python3 train_overlap_digits_resnet34.py \
  --epochs 30 \
  --patience 10 \
  --batch-size 384 \
  --seed 42 \
  --checkpoint-path best_model_resnet34_seed42.pt \
  --submission-path submission_resnet34_seed42.csv
```

### 2. Run TTA inference for one checkpoint

```bash
python3 train_overlap_digits_resnet34_tta.py \
  --checkpoint best_model_resnet34_seed42.pt \
  --seed 42 \
  --submission-path submission_resnet34_tta_seed42.csv
```

### 3. Run baseline models

```bash
python3 naive_bayes_baseline.py
python3 softmax_regression_baseline.py
python3 kernel_svm_baseline.py
```

### 4. Run ensemble scripts

3-seed ensemble:

```bash
python3 ensemble_resnet34_three_softmax.py
```

5-seed geometric mean:

```bash
python3 ensemble_resnet34_five_geom.py
```

7-seed geometric mean:

```bash
python3 ensemble_resnet34_sevenseed_geom.py
```

## Recommended Starting Point

If you want one strong practical pipeline from this repository, start with:

1. train several `ResNet34` models with different seeds
2. generate TTA predictions for each checkpoint
3. ensemble the stronger seeds with geometric mean

For this task, the ResNet-based pipeline is much stronger than the classical baselines.

## Dependencies

Main dependencies used in this project:

- `numpy`
- `pandas`
- `scikit-learn`
- `torch`
- `torchvision`

Install example:

```bash
pip install numpy pandas scikit-learn torch torchvision
```

## Notes

- Validation accuracy and Kaggle leaderboard score are not always aligned.
- High-dimensional weight search can overfit the local validation split.
- In practice, conservative ensemble designs such as equal-weight geometric mean tend to generalize better.
