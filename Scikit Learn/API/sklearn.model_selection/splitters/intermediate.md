# Scikit-Learn – Cross-Validation Splitters

These techniques are available in `sklearn.model_selection` and are used in model evaluation to divide data into training and testing sets.

| Technique | Main purpose |
|---|---|
| `StratifiedShuffleSplit` | Random splitting while preserving class proportions |
| `RepeatedKFold` | Repeating K-Fold multiple times |
| `RepeatedStratifiedKFold` | Repeating K-Fold while preserving class proportions |
| `GroupKFold` | Preventing group overlap between training and testing |
| `GroupShuffleSplit` | Random splitting based on groups |
| `LeaveOneGroupOut` | Testing one entire group at a time |

## 1. StratifiedShuffleSplit

Randomly splits the dataset multiple times while maintaining approximately the same class distribution in training and testing data.

**Example:** A classification dataset with 100 samples.

| Dataset | Class 0 — 80% | Class 1 — 20% |
|---|---:|---:|
| Original dataset — 100 samples | 80 | 20 |
| Training data — 80 samples | 64 | 16 |
| Testing data — 20 samples | 16 | 4 |

```python
from sklearn.model_selection import StratifiedShuffleSplit

cv = StratifiedShuffleSplit(
    n_splits=5,
    test_size=0.2,
    random_state=42
)

for train_idx, test_idx in cv.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Parameters:**

- `n_splits`: Number of random splits.
- `test_size`: Proportion of testing data.
- `train_size`: Proportion of training data.
- `random_state`: Ensures reproducible splits.

**When to use:** Classification, especially imbalanced datasets where you want control over the test size.

**Important note:** Testing samples can appear again in other iterations.

---

## 2. RepeatedKFold

Performs K-Fold cross-validation multiple times with different random partitions.

For example, `n_splits=3` and `n_repeats=2` produces six train-test splits.

```text
Training = T, Testing = E
Repeat 1
Fold 1  E E E E T T T T T T T T
Fold 2  T T T T E E E E T T T T
Fold 3  T T T T T T T T E E E E
Repeat 2
Fold 1  E T T E T T E T T E T T
Fold 2  T E T T E T T E T T E T
Fold 3  T T E T T E T T E T T E
```

Each column represents a sample. Partitions change between repetitions.

```python
from sklearn.model_selection import RepeatedKFold

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

for train_idx, test_idx in cv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Parameters:**

- `n_splits`: Number of folds per repetition.
- `n_repeats`: Number of times K-Fold is repeated.
- `random_state`: Controls randomization.

**Total splits:**

$$
5 \times 3 = 15
$$

**When to use:** Regression or when you want a more stable performance estimate than ordinary K-Fold.

**When not to use:** Grouped data, time-series data or imbalanced classification.

**Disadvantage:** Higher computational cost.

---

## 3. RepeatedStratifiedKFold

Combines `RepeatedKFold` and stratified sampling.

It repeatedly performs K-Fold while maintaining approximately the same class proportions in every fold.

```text
Class 0 = 0, Class 1 = 1
Repeat 1
Fold 1: 1 0 0 0 0   80% / 20%
Fold 2: 0 1 0 0 0   80% / 20%
Fold 3: 0 0 1 0 0   80% / 20%
Repeat 2
Fold 1: 0 1 0 0 0   80% / 20%
Fold 2: 0 0 1 0 0   80% / 20%
Fold 3: 0 0 0 1 0   80% / 20%
```

Class proportions are maintained even when sample assignments change.

```python
from sklearn.model_selection import RepeatedStratifiedKFold

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

for train_idx, test_idx in cv.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Total splits:** 5 × 3 = 15.

**When to use:**

- Binary and multiclass classification.
- Imbalanced datasets.
- When a more stable performance estimate is required.

**When not to use:** Regression, grouped data or time-series data.

---

## Understanding grouped data

Before learning the next three techniques, understand what a group is.

Consider a medical dataset:

| Sample | Patient ID | Blood pressure | Target |
|---|---|---:|---:|
| 0 | A | 120 | 0 |
| 1 | A | 125 | 0 |
| 2 | B | 140 | 1 |
| 3 | B | 145 | 1 |
| 4 | C | 110 | 0 |
| 5 | C | 115 | 0 |

Here, each patient is a group containing multiple observations.

```python
groups = ["A", "A", "B", "B", "C", "C"]
```

If the same patient appears in training and testing data, the model may produce misleadingly high performance.

Group-based splitting prevents this type of **data leakage**.

---

## 4. GroupKFold

Divides data into K folds without allowing the same group to appear in both training and testing data.

Each group appears in the testing set exactly once across all folds.

| | Training | Testing |
|---|---|---|
| Fold 1 | C D E F | A B |
| Fold 2 | A B E F | C D |
| Fold 3 | A B C D | E F |

Each letter represents an entire group.

```python
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=3)

for train_idx, test_idx in cv.split(X, y, groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Parameters:**

- `n_splits`: Number of folds.
- `shuffle`: Whether to shuffle groups before splitting.
- `random_state`: Controls shuffling when enabled.

**When to use:** Patient records, customer transactions, employee records and multiple observations from the same device.

**Important notes:**

- Number of unique groups must be at least `n_splits`.
- Class proportions are not guaranteed.
- `shuffle` and `random_state` were added in Scikit-Learn 1.6.

---

## 5. GroupShuffleSplit

Randomly divides entire groups into training and testing sets multiple times.

Unlike `GroupKFold`, the same group may appear in the testing set across different iterations.

| | Training | Testing |
|---|---|---|
| Split 1 | A C D F | B E |
| Split 2 | B C D F | A E |
| Split 3 | A B D E | C F |
| Split 4 | A C E F | B D |

```python
from sklearn.model_selection import GroupShuffleSplit

cv = GroupShuffleSplit(
    n_splits=5,
    test_size=0.2,
    random_state=42
)

for train_idx, test_idx in cv.split(X, y, groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Parameters:**

- `n_splits`: Number of random splits.
- `test_size`: Number or proportion of testing groups.
- `train_size`: Number or proportion of training groups.
- `random_state`: Controls randomization.

**When to use:** When you want random group-based splitting with a customizable testing size.

**Important note:** `test_size=0.2` means approximately 20% of the **groups**, not 20% of the samples. [Scikit-Learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

---

## 6. LeaveOneGroupOut (LOGO)

Uses one entire group for testing and all remaining groups for training in each iteration.

| | Training | Testing |
|---|---|---|
| Split 1 | B C D E | A |
| Split 2 | A C D E | B |
| Split 3 | A B D E | C |
| Split 4 | A B C E | D |
| Split 5 | A B C D | E |

```python
from sklearn.model_selection import LeaveOneGroupOut

cv = LeaveOneGroupOut()

for train_idx, test_idx in cv.split(X, y, groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

**Parameters:** No constructor parameters are required.

**Total splits = Number of unique groups.**

For example, 10 patients produce 10 splits.

**When to use:** Evaluating how well a model performs on completely unseen patients, customers, hospitals or devices.

**When not to use:** Datasets containing a very large number of groups because of computational cost.

---

## 7. Using splitters with cross_val_score()

You do not need to manually iterate through every split when evaluating a model.

### Normal classification

```python
from sklearn.model_selection import (
    cross_val_score,
    RepeatedStratifiedKFold
)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

scores = cross_val_score(
    model, X, y,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

print("Mean Accuracy:", scores.mean())
print("Standard Deviation:", scores.std())
```

### Grouped classification

```python
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=5)

scores = cross_val_score(
    model, X, y,
    groups=groups,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

print("Mean Accuracy:", scores.mean())
```

`cross_val_score()` automatically handles data splitting, model training and evaluation.

---

## 8. Comparison

| Technique | Stratified | Group-aware | Total splits |
|---|---|---|---|
| `StratifiedShuffleSplit` | Yes | No | n_splits |
| `RepeatedKFold` | No | No | splits × repeats |
| `RepeatedStratifiedKFold` | Yes | No | splits × repeats |
| `GroupKFold` | No | Yes | n_splits |
| `GroupShuffleSplit` | No | Yes | n_splits |
| `LeaveOneGroupOut` | No | Yes | Unique groups |

## 9. Which technique should you use?

| Situation | Best approach |
|---|---|
| Regression | `RepeatedKFold` |
| Classification | `RepeatedStratifiedKFold` |
| Imbalanced classification | `RepeatedStratifiedKFold` |
| Random classification splits | `StratifiedShuffleSplit` |
| Grouped datasets | `GroupKFold` |
| Random group-based splits | `GroupShuffleSplit` |
| Testing individual unseen groups | `LeaveOneGroupOut` |
| Grouped and imbalanced classification | `StratifiedGroupKFold` |
| Time-series datasets | `TimeSeriesSplit` |

## 10. Common mistakes and best practices

| Common mistake | Best practice |
|---|---|
| Applying K-Fold to grouped data | Use group-aware splitters |
| Ignoring class imbalance | Use stratified splitters and suitable metrics |
| Scaling before cross-validation | Use `Pipeline` |
| Oversampling before splitting | Apply oversampling only inside training folds |
| Not setting `random_state` | Set it for randomized splitters |
| Using too many repetitions | Balance evaluation stability and computation |
| Using accuracy alone for imbalanced data | Consider F1, recall, balanced accuracy or PR-AUC |
| Selecting models using the final test set | Keep an independent final test set |

**Important notes:**

- These splitters only generate training and testing indices. They do not train models themselves.
- `cv.split()` returns positional indices. The examples assume NumPy arrays; for Pandas DataFrames and Series, use `.iloc[train_idx]` and `.iloc[test_idx]`.
- Stratification preserves class proportions; it does not correct class imbalance.
- Group-based splitting prevents group overlap but does not necessarily preserve class proportions.
- Repeated cross-validation improves evaluation stability, not necessarily model accuracy.

**Official documentation:** [Scikit-Learn Cross-Validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html)
