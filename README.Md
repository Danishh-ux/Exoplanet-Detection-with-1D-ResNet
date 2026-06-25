# Exoplanet Detection Using Deep Learning and 1D ResNet

## Overview

This project focuses on detecting exoplanets from stellar light curve data using Deep Learning. The goal is to classify whether a star contains an exoplanet based on brightness measurements collected over time.

What initially appeared to be a straightforward binary classification problem quickly became a challenging machine learning task due to the extreme class imbalance present in the dataset. Through extensive experimentation, I explored data preprocessing, imbalance handling techniques, optimization strategies, and neural network architectures before arriving at a robust solution based on a custom 1D Residual Network (ResNet).

---

## Dataset

This project uses the Kepler Exoplanet dataset available on Kaggle.

Dataset:
https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data

Download the dataset manually and place the files inside:

data/
├── exoTrain.csv
└── exoTest.csv

The dataset consists of stellar light curves where:

- **Class 0:** Normal Star
- **Class 1:** Exoplanet

### Class Distribution

```text
Train: [4292 Normal Stars, 31 Exoplanets]
Validation: [758 Normal Stars, 6 Exoplanets]
Test: [565 Normal Stars, 5 Exoplanets]
```

Only 42 exoplanet samples exist in the entire dataset, meaning the positive class represents less than **1%** of all observations.

This severe imbalance makes accuracy an unreliable evaluation metric and significantly increases the difficulty of detecting exoplanets.

---

## Challenges

During development, several major challenges emerged:

- Extreme class imbalance
- Highly unstable minority-class performance
- Misleading accuracy scores
- Very small number of positive examples
- Noisy astronomical time-series data
- Large fluctuations in validation F1 scores

One of the most important lessons from this project was learning that data quality and class distribution often matter more than model complexity.

---

## Data Preprocessing

To improve signal quality, several preprocessing techniques were applied.

### 1. Missing Value Handling

```python
np.nan_to_num()
```

- Replaced NaN values
- Removed infinite values
- Improved numerical stability

### 2. Spike Removal

A median filter was applied to each light curve:

```python
median_filter()
```

Purpose:

- Remove sudden measurement spikes
- Reduce sensor noise
- Preserve transit patterns

### 3. Per-Sample Normalization

Each light curve was normalized independently:

```python
(X - mean) / std
```

Benefits:

- Standardized brightness scales
- Improved optimization stability
- Forced the model to focus on signal shape instead of magnitude

---

## Initial CNN Approach

The first model was a standard 1D CNN consisting of:

- Conv1D Layers
- Batch Normalization
- LeakyReLU Activations
- Max Pooling
- Fully Connected Classifier

Despite decreasing training loss, validation performance remained unstable.

Example results:

```text
Recall:    1.0000
Precision: 0.0071
F1 Score:  0.0141
```

The model frequently predicted the positive class for nearly every sample, producing extremely poor precision despite perfect recall.

This demonstrated that lower loss does not necessarily imply better classification performance.

---

## Techniques Explored

Throughout the project, multiple approaches were tested:

### Data-Level Methods

- SMOTE
- SMOTETomek
- Threshold tuning

### Training Improvements

- WeightedRandomSampler
- Focal Loss
- Adam Optimizer
- AdamW Optimizer
- Weight Decay
- Learning Rate Scheduler
- Model Checkpointing

### Evaluation Improvements

- Classification Reports
- Confusion Matrices
- F1 Score Monitoring
- Stratified K-Fold Cross Validation

---

## Weighted Sampling

One of the most impactful improvements was the use of:

```python
WeightedRandomSampler
```

Without weighted sampling, many training batches contained few or no exoplanet examples.

Weighted sampling increased minority-class exposure and significantly improved learning.

---

## Focal Loss

Standard Binary Cross Entropy treats all samples equally.

To better handle extreme imbalance, Focal Loss was implemented:

```python
FL = α(1 - pt)^γ * BCE
```

Benefits:

- Focused learning on difficult examples
- Reduced influence of easy majority-class samples
- Improved minority-class detection

Parameters used:

```python
alpha = 0.25
gamma = 2.0
```

---

## Final Model: 1D ResNet

Initially, I assumed Residual Networks were only applicable to image classification tasks. During research, I learned that residual learning can also be applied to one-dimensional time-series data.

The final architecture consisted of:

- Initial Conv1D Block
- Four Residual Blocks
- Adaptive Global Average Pooling
- Fully Connected Output Layer

Residual connections allow the network to learn:

```text
Output = F(x) + x
```

instead of:

```text
Output = F(x)
```

This improves gradient flow and helps preserve important signal information.

---

## Results

### Best Validation Performance

```text
Validation F1 Score = 0.9091
```

### 5-Fold Stratified Cross Validation

```text
Fold 1: 0.4545
Fold 2: 0.8421
Fold 3: 0.7778
Fold 4: 0.5333
Fold 5: 0.6667
```

### Average Cross-Validation F1

```text
0.6549
```

### Final Test Classification Report

```text
Non-Exoplanet:
Precision: 1.00
Recall:    1.00
F1:        1.00

Exoplanet:
Precision: 1.00
Recall:    1.00
F1:        1.00
```

Because only five exoplanet samples exist in the test set, the cross-validation score is considered a more reliable indicator of real-world performance.

---

## Key Learnings

This project taught me several important machine learning concepts:

- Class imbalance can be more challenging than model architecture.
- Accuracy is often misleading for imbalanced datasets.
- F1 Score is a better metric for minority-class evaluation.
- Data preprocessing significantly impacts model performance.
- Weighted sampling can dramatically improve minority-class learning.
- Focal Loss is effective for difficult classification tasks.
- Residual Networks can be applied to time-series data using 1D convolutions.
- Cross-validation is essential when positive samples are scarce.
- Building a successful ML system requires improving the entire pipeline, not just the neural network.

---

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- SciPy

---

## Future Improvements

Potential future work includes:

- Hyperparameter optimization
- Data augmentation for light curves
- Transformer-based architectures
- Ensemble learning methods
- More advanced astronomical signal preprocessing
- Larger exoplanet datasets

---

## Conclusion

This project evolved from a simple CNN experiment into a comprehensive exploration of imbalanced classification, time-series deep learning, and model optimization.

Beyond the final performance metrics, the most valuable outcome was developing a deeper understanding of how data preprocessing, class imbalance handling, evaluation methodology, and architecture design work together to create effective machine learning systems.