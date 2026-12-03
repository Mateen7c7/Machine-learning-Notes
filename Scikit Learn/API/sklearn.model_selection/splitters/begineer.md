# Scikit-Learn: Data Splitting & Cross-Validation

All these methods belong to `sklearn.model_selection`. They are used to split datasets for training, testing and evaluating machine learning models.

| Method | Purpose |
|---|---|
| `train_test_split` | Split data once into training and testing sets |
| `KFold` | Divide data into K folds for cross-validation |
| `StratifiedKFold` | Preserve class proportions in each fold |
| `ShuffleSplit` | Create multiple random train-test splits |
| `LeaveOneOut` | Use one sample for testing in each iteration |

## 1. `train_test_split`

Splits the dataset into training and testing sets once.

```text
Dataset — 100 samples
[            80% Train            ][20% Test]
```

### Example

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)
```

### Important parameters

| Parameter | Description |
|---|---|
| `test_size` | Proportion or number of testing samples |
| `train_size` | Proportion or number of training samples |
| `random_state` | Makes the split reproducible |
| `shuffle` | Randomly shuffles data before splitting |
| `stratify` | Preserves class proportions |

For classification, you can preserve class proportions using:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

**When to use:** Simple model training and final model evaluation.

**Limitation:** Performance may depend on a single random split.

## 2. `KFold`

Divides the dataset into K approximately equal parts (folds). Each fold is used for validation once, while the remaining folds are used for training.

**5-Fold Cross-Validation**

| | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| Iteration 1 | 🟩 | 🟦 | 🟦 | 🟦 | 🟦 |
| Iteration 2 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 |
| Iteration 3 | 🟦 | 🟦 | 🟩 | 🟦 | 🟦 |
| Iteration 4 | 🟦 | 🟦 | 🟦 | 🟩 | 🟦 |
| Iteration 5 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 |

🟦 Training · 🟩 Validation

For 100 samples and 5 folds:

- Training samples per iteration: 80
- Validation samples per iteration: 20
- Total iterations: 5
- Every sample is used for validation exactly once.

### Example

```python
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model = LinearRegression()

scores = cross_val_score(model, X, y, cv=kf)

print(scores)
print(scores.mean())
```

### Important parameters

| Parameter | Default | Description |
|---|---|---|
| `n_splits` | 5 | Number of folds |
| `shuffle` | False | Shuffle before creating folds |
| `random_state` | None | Reproducible splits when shuffling |

**When to use:** Regression and general cross-validation.

**When not to use:** Imbalanced classification or time-series datasets. [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html)

## 3. `StratifiedKFold`

Works like `KFold`, but maintains approximately the same class proportions in each fold.

### Example scenario

Suppose a classification dataset contains 100 samples:

- Class 0: 80 samples
- Class 1: 20 samples

**Original dataset**

🟦🟦🟦🟦🟧 (80 : 20)

**5 stratified folds**

| Fold | Class 0 | Class 1 |
|---|---|---|
| Fold 1 | 🟦 16 | 🟧 4 |
| Fold 2 | 🟦 16 | 🟧 4 |
| Fold 3 | 🟦 16 | 🟧 4 |
| Fold 4 | 🟦 16 | 🟧 4 |
| Fold 5 | 🟦 16 | 🟧 4 |

🟦 Class 0 · 🟧 Class 1

Each fold maintains the original 80:20 class ratio in this example.

### Example

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

scores = cross_val_score(
    model, X, y,
    cv=skf,
    scoring="accuracy"
)

print(scores.mean())
```

### Important parameters

| Parameter | Default | Description |
|---|---|---|
| `n_splits` | 5 | Number of folds |
| `shuffle` | False | Shuffle samples within each class |
| `random_state` | None | Reproducible splits |

**When to use:** Binary classification, multiclass classification and imbalanced classification.

**When not to use:** Regression with continuous target values.

**Important:** Stratification preserves class proportions; it does not balance the dataset. [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)

## 4. `ShuffleSplit`

Generates multiple independent random train-validation splits.

Unlike `KFold`, validation samples can appear again in different iterations, and some samples may never be selected for validation.

**3 random splits — 10 samples**

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Split 1 | 🟦 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 |
| Split 2 | 🟩 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 | 🟦 |
| Split 3 | 🟦 | 🟦 | 🟩 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 |

🟦 Training · 🟩 Validation

Sample 3 appears in validation twice.

### Example

```python
from sklearn.model_selection import ShuffleSplit, cross_val_score

ss = ShuffleSplit(
    n_splits=5,
    test_size=0.2,
    random_state=42
)

scores = cross_val_score(model, X, y, cv=ss)

print(scores.mean())
```

### Important parameters

| Parameter | Default | Description |
|---|---|---|
| `n_splits` | 10 | Number of random splits |
| `test_size` | None | Validation set size |
| `train_size` | None | Training set size |
| `random_state` | None | Reproducible splits |

**When to use:** Large datasets, repeated random evaluation and flexible train-validation sizes.

**When not to use:** When every sample must be validated exactly once.

**Important:** Use `StratifiedShuffleSplit` when class proportions must be preserved. [ShuffleSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ShuffleSplit.html) · [StratifiedShuffleSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html)

## 5. `LeaveOneOut` (LOOCV)

Uses one sample for validation and all remaining samples for training in each iteration.

**Leave-One-Out Cross-Validation — 6 samples**

| | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Iteration 1 | 🟩 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 |
| Iteration 2 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 | 🟦 |
| Iteration 3 | 🟦 | 🟦 | 🟩 | 🟦 | 🟦 | 🟦 |
| Iteration 4 | 🟦 | 🟦 | 🟦 | 🟩 | 🟦 | 🟦 |
| Iteration 5 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 | 🟦 |
| Iteration 6 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 |

🟦 Training · 🟩 Validation

For 100 samples:

- Training samples: 99
- Validation samples: 1
- Total iterations: 100

It is equivalent to `KFold(n_splits=n_samples)`.

### Example

```python
from sklearn.model_selection import LeaveOneOut, cross_val_score

loo = LeaveOneOut()

scores = cross_val_score(
    model, X, y,
    cv=loo,
    scoring="neg_mean_absolute_error"
)

print(-scores.mean())
```

### Parameters

`LeaveOneOut()` has no constructor parameters.

**When to use:** Very small datasets where maximizing training data is important.

**When not to use:** Large datasets because it is computationally expensive.

**Important:** Metrics such as R² and ROC-AUC are not suitable for individual single-sample validation folds. [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneOut.html)

---

## 6. Understanding the `.split()` method

All four cross-validation splitter classes provide a `.split()` method that returns training and validation indices.

```python
import numpy as np
from sklearn.model_selection import KFold

X = np.array([10, 20, 30, 40, 50, 60])

kf = KFold(n_splits=3)

for train_idx, val_idx in kf.split(X):
    print("Train:", train_idx)
    print("Validation:", val_idx)
```

**Output:**

```text
Train: [2 3 4 5]
Validation: [0 1]

Train: [0 1 4 5]
Validation: [2 3]

Train: [0 1 2 3]
Validation: [4 5]
```

For `StratifiedKFold`, use `skf.split(X, y)` because it requires class labels.

## 7. Comparison

| Feature | Train Test Split | KFold | StratifiedKFold | ShuffleSplit | LeaveOneOut |
|---|---|---|---|---|---|
| Iterations | 1 | K | K | Custom | N |
| Class preservation | Optional | No | Yes | No | No |
| Validation overlap | N/A | No | No | Possible | No |
| Custom test size | Yes | No | No | Yes | No |
| Computational cost | Low | Moderate | Moderate | Variable | Usually high |

### Interactive comparison

| Control | Default | Range | Step |
|---|---:|---|---:|
| Dataset samples | 100 | 20–1000 | 10 |
| Number of folds / splits | 5 | 2–10 | 1 |
| Test size for random splits | 20% | 10–50% | 5% |

🟦 Train · 🟩 Test / Validation

| Method | Iterations | Training | Validation/testing |
|---|---:|---:|---:|
| train_test_split | 1 | 80 | 20 |
| KFold | 5 | 80 | 20 |
| StratifiedKFold | 5 | 80 | 20 |
| ShuffleSplit | 5 | 80 | 20 |
| LeaveOneOut | 100 | 99 | 1 |

For K-fold methods, fold sizes may differ by one sample.

Calculation rules from the interactive comparison:

| Method | Iterations | Validation/testing samples (v) | Training samples |
|---|---|---|---|
| train_test_split | 1 | ceil(n × p / 100) | n − v |
| KFold | k | ceil(n / k) | n − v |
| StratifiedKFold | k | ceil(n / k) | n − v |
| ShuffleSplit | k | ceil(n × p / 100) | n − v |
| LeaveOneOut | n | 1 | n − v |

## 8. Which method should you use?

| Scenario | Best approach |
|---|---|
| Simple train-test splitting | `train_test_split` |
| Regression | `KFold` |
| Classification | `StratifiedKFold` |
| Imbalanced classification | `StratifiedKFold` |
| Multiple flexible random splits | `ShuffleSplit` |
| Very small dataset | Consider `LeaveOneOut` |
| Time-series data | `TimeSeriesSplit` |
| Grouped datasets | `GroupKFold` |

## 9. Recommended ML workflow

```mermaid
flowchart TD
    A[Original Dataset] -->|train_test_split| B[80% Training Data]
    A --> C[20% Testing Data]
    B --> D[Cross-Validation: KFold / StratifiedKFold]
    D --> E[Hyperparameter Tuning]
    E --> F[Train Best Model]
    C --> G[Keep untouched during training and tuning]
    F --> H[Final Model Evaluation: Using unseen testing data]
    G --> H
```

## 10. Common mistakes & best practices

| Common mistake | Best practice |
|---|---|
| Preprocessing before cross-validation | Use `Pipeline` to prevent data leakage |
| Using test data for tuning | Keep test data untouched |
| Using KFold for imbalanced classification | Use `StratifiedKFold` |
| Using random splits for time-series data | Use `TimeSeriesSplit` |
| Using LOOCV on large datasets | Prefer 5-fold or 10-fold CV |
| Not setting `random_state` when shuffling | Set an integer for reproducibility |
| Using only accuracy for imbalanced data | Consider F1, recall or PR-AUC |

**Recommended default:** Use 5-fold `KFold` for independent regression samples and 5-fold `StratifiedKFold` for independent classification samples.

The examples assume that `X` contains input features and `y` contains target values.

**Official documentation:** [Scikit-Learn Model Selection](https://scikit-learn.org/stable/api/sklearn.model_selection.html)
