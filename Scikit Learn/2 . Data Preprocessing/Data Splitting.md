# Data Splitting in Scikit-Learn

**Data splitting** is the process of dividing a dataset into separate subsets to train, validate and evaluate a machine learning model on unseen data.

## 1. Types of data splits

**Train--Test Split (80:20)**

Training 80% \| Test 20%

**Train--Validation--Test Split (70:15:15)**

Training 70% \| Validation 15% \| Testing 15%

  Dataset          Purpose
  ---------------- ------------------------------------------
  Training set     Train the model and learn patterns.
  Validation set   Tune hyperparameters and select models.
  Testing set      Evaluate the final model on unseen data.

## 2. Train-Test Split

Scikit-Learn provides the `train_test_split()` function to split datasets.

https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html#sklearn.model_selection.train_test_split


### Syntax

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
```

### Important parameters

  Parameter        Description
  ---------------- ----------------------------------------------------------
  `X`              Input features
  `y`              Target variable
  `test_size`      Proportion of testing data
  `train_size`     Proportion of training data
  `random_state`   Makes splitting reproducible
  `shuffle`        Randomly shuffles data before splitting. Default: `True`
  `stratify`       Preserves class proportions across subsets

### Example

``` python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
```

**Output:**

``` text
(120, 4)
(30, 4)
```

The Iris dataset contains 150 samples and 4 features.

## 3. Train-Validation-Test Split

Scikit-Learn does not provide a dedicated three-way splitting function. We can use `train_test_split()` twice.

``` python
# Split into 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Split temporary data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
```

``` text
Original data (100%)
├── Training (70%)
└── Temporary (30%)
    ├── Validation (15%)
    └── Test (15%)
```

## 4. Stratified Splitting

Stratified splitting maintains approximately the same class proportions in training and testing datasets.

Consider a dataset containing 1,000 samples:

  Dataset              Class 0 (90%)   Class 1 (10%)
  ------------------ --------------- ---------------
  Original dataset               900             100
  Training set                   720              80
  Testing set                    180              20

``` python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

**When to use:** Classification problems, especially imbalanced datasets.

**When not to use:** Directly on continuous regression targets.

## 5. Data splitting methods

  Method                     Best suited for
  -------------------------- ---------------------------------
  `train_test_split()`       General machine learning
  `StratifiedShuffleSplit`   Repeated stratified splitting
  `KFold`                    Cross-validation
  `StratifiedKFold`          Classification cross-validation
  `TimeSeriesSplit`          Time-series data
  `GroupShuffleSplit`        Group-based datasets
  `GroupKFold`               Group-based cross-validation

## 6. Interactive split calculator

Total dataset samples: 1000

Test size: 20% (range: 10--50%, step: 5%)

Training 80% \| Testing 20%

Training samples: 800

Testing samples: 200

``` python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
```

Calculator logic (static Markdown equivalent):

``` python
import math

total = 1000
test = 20
testing = math.ceil(total * test / 100)
training = total - testing
```

## 7. Common mistakes

  -------------------------------------------------------------------------------------------------
  Mistake                              How to avoid it
  ------------------------------------ ------------------------------------------------------------
  Preprocessing before splitting       Split first, then fit preprocessing on training data only.

  Training on test data                Keep testing data separate.

  Shuffling time-series data           Use chronological splitting.

  Ignoring class imbalance             Use `stratify=y` where appropriate.

  Tuning using test data               Use validation data or cross-validation.

  Same group in training and testing   Use group-based splitting.
  -------------------------------------------------------------------------------------------------

## 8. Important best practices

-   Use `random_state` for reproducibility.
-   Use stratified splitting for classification when appropriate.
-   Use Scikit-Learn `Pipeline` to prevent preprocessing-related data leakage.
-   Use cross-validation for reliable model selection.
-   Keep the test dataset untouched until final evaluation.

**Best approach:** For typical independent and identically distributed datasets, start with an 80:20 train-test split, perform cross-validation on the training set, and evaluate the selected model on the test set.

The 80:20 ratio and `random_state=42` are conventional example choices, not mandatory values. The appropriate split depends on dataset size, structure and model requirements.
