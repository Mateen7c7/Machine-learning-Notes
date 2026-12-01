# Machine Learning Fundamentals in Scikit-Learn

## 1. Training, Validation and Testing Datasets

A dataset is usually divided into three parts to train, improve and evaluate a machine learning model.

**Training (70%) | Validation (15%) | Testing (15%)**

| Dataset | Purpose |
|---|---|
| Training | Used to teach the model. |
| Validation | Used to select and tune the model. |
| Testing | Used to evaluate the final model on unseen data. |

### Scikit-Learn example

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)

# 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42,
    stratify=y
)

# Divide temporary data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)
```

`stratify=y` helps maintain similar class proportions across datasets.

**Best practice:** Prefer cross-validation (`cross_val_score`, `GridSearchCV`) for model selection, especially with smaller datasets. Keep the test dataset separate.

---

## 2. Parameters vs Hyperparameters

| Feature | Parameters | Hyperparameters |
|---|---|---|
| Meaning | Internal model values | Model configuration settings |
| Determined by | Training algorithm | Developer or tuning algorithm |
| When determined | During training | Before training |
| Examples | Weights, coefficients | `max_depth`, `n_neighbors`, `C` |

### Parameters example

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print(model.coef_)
print(model.intercept_)
```

Here, `coef_` and `intercept_` are parameters learned from training data.

### Hyperparameters example

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)
```

Here, `max_depth` and `min_samples_split` are hyperparameters.

**Best practice:** Use `GridSearchCV` or `RandomizedSearchCV` to find suitable hyperparameters instead of selecting them randomly without evaluation.

---

## 3. Overfitting and Underfitting

| Underfitting | Good fit | Overfitting |
|---|---|---|
| Too simple | Learns the pattern | Too complex |

### Underfitting

The model is too simple to learn important patterns from the training data.

### Overfitting

The model learns training data too closely, including noise, and performs poorly on unseen data.

| Condition | Training accuracy | Validation accuracy |
|---|---:|---:|
| Underfitting | 60% | 58% |
| Good fit | 96% | 94% |
| Overfitting | 100% | 70% |

*Illustrative accuracy values.*

### Scikit-Learn example

```python
from sklearn.tree import DecisionTreeClassifier

for depth in [1, 3, None]:

    model = DecisionTreeClassifier(
        max_depth=depth, random_state=42
    )

    model.fit(X_train, y_train)

    print("Depth:", depth)
    print("Training:", model.score(X_train, y_train))
    print("Validation:", model.score(X_val, y_val))
```

| Configuration | Possible behaviour |
|---|---|
| `max_depth=1` | Underfitting |
| `max_depth=3` | Balanced fitting |
| `max_depth=None` | Overfitting |

### How to fix them

| Underfitting | Overfitting |
|---|---|
| Increase model complexity | Reduce model complexity |
| Add useful features | Remove irrelevant features |
| Reduce regularization | Increase regularization |
| Improve feature engineering | Collect more training data |

**Best practice:** Compare training and validation scores instead of relying only on training accuracy.

---

## 4. Bias-Variance Trade-off

**Bias:** Error caused by a model making overly simple assumptions.

**Variance:** How much a model's predictions change when it is trained on different training datasets.

- High bias → Underfitting.
- High variance → Often overfitting.
- Balanced bias and variance → Better generalization.

| Model complexity | Bias² | Variance | Total error |
|---|---|---|---|
| Simple | High | Low | High |
| Best balance | Moderate | Moderate | Low |
| Complex | Low | High | High |

*Illustrative bias-variance trade-off*

### Interactive Decision Tree example

Adjust model complexity (static representation):

| Configuration | Bias | Variance | Result |
|---|---|---|---|
| max_depth = 1 | High | Low | Likely underfitting |
| max_depth = 3 | Moderate | Moderate | Potentially balanced fit |
| max_depth = 20 | Low | High | Higher risk of overfitting |

*Conceptual illustration, not actual measured results.*

```python
model = DecisionTreeClassifier(max_depth=3)
```

**Goal:** Find the appropriate model complexity that minimizes error on unseen data.

---

## 5. Generalization

Generalization is the ability of a trained model to perform well on new, unseen data.

```text
Training data (Learn patterns)
    ↓
Trained model (Predictions)
    ↓
Unseen data (Evaluate model)
```

### Scikit-Learn example

```python
model = DecisionTreeClassifier(
    max_depth=3, random_state=42
)

model.fit(X_train, y_train)

print("Training:", model.score(X_train, y_train))
print("Testing:", model.score(X_test, y_test))
```

For example:

| Dataset | Accuracy |
|---|---:|
| Training | 97% |
| Testing | 95% |

High accuracy on both datasets suggests good generalization.

**Best practices:** Use cross-validation, regularization, representative training data and independent test data.

---

## 6. Data Leakage

Data leakage occurs when information that should not be available during training influences the model.

It produces misleadingly high performance scores.

### Wrong approach

**Incorrect: Scaling before splitting**

```text
Entire dataset
    ↓
Fit scaler on entire dataset
    ↓
Training data | Testing data
```

Test data information influences scaling.

```python
from sklearn.preprocessing import StandardScaler

# Wrong: scaler learns from the entire dataset
X_scaled = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2
)
```

### Correct approach

**Correct: Splitting before scaling**

```text
Entire dataset
    ↓
Training data       Testing data
    ↓                   ↓
fit_transform()     transform()
```

Only training data determines scaling parameters.

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

### Best approach: Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression())
])

model.fit(X_train, y_train)

print(model.score(X_test, y_test))
```

A pipeline ensures preprocessing is fitted on training data when used correctly, including during cross-validation.

### Common data leakage mistakes

| Mistake | How to avoid |
|---|---|
| Scaling before splitting | Split first |
| Imputation before splitting | Fit imputer on training data |
| Feature selection on entire dataset | Use a pipeline |
| Using future information | Use chronological splitting |
| Tuning using test data | Use validation or cross-validation |

---

## 7. Reproducibility and `random_state`

Reproducibility means obtaining consistent results when running the same experiment again under the same conditions.

`random_state` controls randomness in supported Scikit-Learn operations.

### Without random_state

```python
train_test_split(X, y, test_size=0.2)
```

Different executions may produce different splits.

### With random_state

```python
train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Repeated executions produce the same split for the same input data.

**Interactive random_state demonstration (static representation)**

| Seed | Training (80%) | Testing (20%) |
|---|---|---|
| Seed 42 | 1, 4, 3, 19, 5, 2, 7, 10, 13, 12, 9, 16, 17, 20, 8, 18 | 11, 6, 15, 14 |
| Seed 10 | 1, 3, 20, 2, 5, 11, 15, 18, 7, 8, 13, 19, 9, 17, 10, 6 | 4, 12, 16, 14 |
| Seed 100 | 5, 9, 7, 6, 11, 20, 13, 12, 14, 2, 19, 18, 1, 10, 3, 8 | 15, 16, 17, 4 |

*Illustrative seeded shuffle. Selecting the same seed restores the same arrangement.*

### Where to use random_state

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

model = RandomForestClassifier(random_state=42)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

**Important notes:**

- `42` has no special technical advantage. Other valid integers also work.
- `random_state` does not directly improve accuracy.
- Not every Scikit-Learn algorithm has a `random_state` parameter.
- Maintain consistent data, code and library versions for reproducibility.

---

## Recommended ML workflow

1. Load dataset
2. Split training and testing data
3. Build preprocessing and model pipeline
4. Cross-validation and hyperparameter tuning
5. Refit the best model on training data
6. Evaluate on untouched testing data
7. Deploy model

## Quick revision

| Concept | Remember |
|---|---|
| Training | Learn patterns |
| Validation | Select and tune models |
| Testing | Final evaluation |
| Parameters | Learned values |
| Hyperparameters | Configuration settings |
| Underfitting | Model is too simple |
| Overfitting | Model learns training data too closely |
| Bias | Error from simplifying assumptions |
| Variance | Sensitivity to training data |
| Generalization | Performance on unseen data |
| Data leakage | Improper access to information |
| Reproducibility | Consistent experimental results |

**Important best practice:** Use `Pipeline` + `GridSearchCV` + an independent test dataset for reliable machine learning model development.
