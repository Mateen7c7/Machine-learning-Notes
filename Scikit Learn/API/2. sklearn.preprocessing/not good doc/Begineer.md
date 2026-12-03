# Scikit-learn Preprocessing

Preprocessing is the process of converting raw data into a suitable format before training a machine learning model.

The `sklearn.preprocessing` module provides tools for feature scaling, categorical encoding and data transformation.

## 1. StandardScaler

Standardizes numerical features so that they have a **mean of 0 and a standard deviation of 1** (for nonconstant features).

**Formula:**

$$
z=\frac{x-\mu}{\sigma}
$$

- $x$ = Original value
- $\mu$ = Mean
- $\sigma$ = Standard deviation

**Example:**

```python
from sklearn.preprocessing import StandardScaler

X = [[10], [20], [30], [40], [50]]

scaler = StandardScaler()
result = scaler.fit_transform(X)

print(result.round(2))
```

**Output:**

```text
[[-1.41]
 [-0.71]
 [ 0.00]
 [ 0.71]
 [ 1.41]]
```

**When to use:** Linear Regression, Logistic Regression, SVM, KNN and PCA.

**When to avoid:** When the dataset contains extreme outliers, consider RobustScaler.

---

## 2. scale()

It is the functional alternative to `StandardScaler`. It performs the same standardization without creating a scaler object.

**Example:**

```python
from sklearn.preprocessing import scale

X = [[10], [20], [30], [40], [50]]

result = scale(X)

print(result.round(2))
```

**Output:**

```text
[[-1.41]
 [-0.71]
 [ 0.00]
 [ 0.71]
 [ 1.41]]
```

**Best practice:** Prefer `StandardScaler` for machine learning projects because it allows you to reuse the training data's mean and standard deviation on test data.

---

## 3. MinMaxScaler

Scales numerical features into a specific range, usually **0 to 1**.

**Formula:**

$$
x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}
$$

**Example:**

```python
from sklearn.preprocessing import MinMaxScaler

X = [[10], [20], [30], [40], [50]]

scaler = MinMaxScaler(feature_range=(0, 1))
result = scaler.fit_transform(X)

print(result)
```

**Output:**

```text
[[0.00]
 [0.25]
 [0.50]
 [0.75]
 [1.00]]
```

| Original values | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| MinMaxScaler ↓ | 0 | 0.25 | 0.5 | 0.75 | 1 |

*Original values transformed into the range 0 to 1.*

**When to use:** Neural networks and algorithms that benefit from bounded feature values.

**When to avoid:** Data with extreme outliers, because minimum and maximum values are affected by them.

**Note:** New unseen values can fall outside the specified range unless `clip=True` is used.

---

## 4. minmax_scale()

Functional alternative to `MinMaxScaler`. It directly scales data into a specified range.

**Example:**

```python
from sklearn.preprocessing import minmax_scale

X = [[10], [20], [30], [40], [50]]

result = minmax_scale(X, feature_range=(0, 1))

print(result)
```

**Output:**

```text
[[0.00]
 [0.25]
 [0.50]
 [0.75]
 [1.00]]
```

**Best practice:** Prefer `MinMaxScaler` when working with training and testing datasets.

---

## 5. RobustScaler

Scales numerical features using the **median and Interquartile Range (IQR)** instead of mean and standard deviation.

It is less influenced by outliers.

**Formula:**

$$
x'=\frac{x-\text{Median}}{\text{IQR}}
$$

$$
IQR=Q_3-Q_1
$$

**Example:**

```python
from sklearn.preprocessing import RobustScaler

X = [[10], [20], [30], [40], [1000]]

scaler = RobustScaler()
result = scaler.fit_transform(X)

print(result)
```

**Output:**

```text
[[-1.0]
 [-0.5]
 [ 0.0]
 [ 0.5]
 [48.5]]
```

Here, `1000` is an outlier.

**StandardScaler vs RobustScaler**

*Same dataset containing an outlier: 1000*

| Original | StandardScaler | RobustScaler |
|---|---:|---:|
| 10 | -0.54 | -1 |
| 20 | -0.51 | -0.5 |
| 30 | -0.49 | 0 |
| 40 | -0.46 | 0.5 |
| 1000 | 2.00 | 48.5 |

*RobustScaler preserves the spacing of normal values without letting the outlier control the scaling. The two plots use different display scales.*

**When to use:** Salary, house prices, income and other datasets containing outliers.

**Important note:** RobustScaler does not remove outliers.

---

## 6. robust_scale()

Functional alternative to `RobustScaler`. It scales data using the median and IQR directly.

**Example:**

```python
from sklearn.preprocessing import robust_scale

X = [[10], [20], [30], [40], [1000]]

result = robust_scale(X)

print(result)
```

**Output:**

```text
[[-1.0]
 [-0.5]
 [ 0.0]
 [ 0.5]
 [48.5]]
```

**Best practice:** Prefer `RobustScaler` for reusable preprocessing and machine learning pipelines.

---

## 7. LabelEncoder

Converts categorical **target labels (y)** into numerical integers.

**Example:**

```python
from sklearn.preprocessing import LabelEncoder

y = ["Cat", "Dog", "Bird", "Dog"]

encoder = LabelEncoder()
result = encoder.fit_transform(y)

print(result)
print(encoder.classes_)
```

**Output:**

```text
[1 2 0 2]

['Bird' 'Cat' 'Dog']
```

| Category | Encoded value |
|---|---:|
| Bird | 0 |
| Cat | 1 |
| Dog | 2 |

You can also convert encoded values back into original labels.

```python
encoder.inverse_transform([0, 1, 2])
```

```text
['Bird', 'Cat', 'Dog']
```

**When to use:** Encoding target labels in classification problems.

**Common mistake:** Using LabelEncoder for input features (`X`). Use OrdinalEncoder or OneHotEncoder instead.

---

## 8. OrdinalEncoder

Converts categorical input features into numerical integers.

It is especially useful when categories have a meaningful order.

**Example:**

```python
from sklearn.preprocessing import OrdinalEncoder

X = [["Low"], ["High"], ["Medium"], ["Low"]]

encoder = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]]
)

result = encoder.fit_transform(X)

print(result)
```

**Output:**

```text
[[0.]
 [2.]
 [1.]
 [0.]]
```

| Category | Encoded value |
|---|---:|
| Low | 0 |
| Medium | 1 |
| High | 2 |

*Categories encoded according to their meaningful order.*

**When to use:** Education levels, satisfaction ratings, clothing sizes and priority levels.

**When to avoid:** Unordered categories such as colors or cities, where integers may introduce a false relationship.

**Best practice:** Explicitly specify the category order for ordinal data.

---

## 9. OneHotEncoder

Converts each category into a separate binary column containing `0` or `1`.

It is useful for categorical features that have no meaningful order.

**Example:**

```python
from sklearn.preprocessing import OneHotEncoder

X = [["Red"], ["Blue"], ["Green"], ["Red"]]

encoder = OneHotEncoder(sparse_output=False)

result = encoder.fit_transform(X)

print(result)
print(encoder.get_feature_names_out(["Color"]))
```

**Output:**

```text
[[0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

| Original | Blue | Green | Red |
|---|---:|---:|---:|
| Red | 0 | 0 | 1 |
| Blue | 1 | 0 | 0 |
| Green | 0 | 1 | 0 |
| Red | 0 | 0 | 1 |

**When to use:** Colors, cities, countries, product categories and other unordered features.

**When to avoid:** Features containing thousands of unique categories, because they can create too many columns.

**Best practice:**

```python
encoder = OneHotEncoder(handle_unknown="ignore")
```

This prevents errors when unseen categories appear in test data.

---

## 10. Binarizer

Converts numerical values into `0` or `1` based on a specified threshold.

- Value greater than threshold → `1`
- Value equal to or below threshold → `0`

**Example:**

```python
from sklearn.preprocessing import Binarizer

X = [[10], [20], [30], [40], [50]]

transformer = Binarizer(threshold=30)
result = transformer.fit_transform(X)

print(result)
```

**Output:**

```text
[[0]
 [0]
 [0]
 [1]
 [1]]
```

**Interactive Binarizer example**

Threshold: 30 (range: 0–60, step: 5)

| Original | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| Transformed | 0 | 0 | 0 | 1 | 1 |

**Transformed output**

`[0, 0, 0, 1, 1]`

*Change the threshold to see how values are converted.*

**When to use:** Creating binary features, threshold-based classification features and presence or absence indicators.

**When to avoid:** When the original numerical magnitude contains important information.

---

## 11. binarize()

Functional alternative to `Binarizer`. It directly converts numerical values into binary values based on a threshold.

**Example:**

```python
from sklearn.preprocessing import binarize

X = [[10], [20], [30], [40], [50]]

result = binarize(X, threshold=30)

print(result)
```

**Output:**

```text
[[0]
 [0]
 [0]
 [1]
 [1]]
```

**Best practice:** Use `Binarizer` when building preprocessing pipelines and `binarize()` for quick transformations.

---

## Summary and comparison

| Method | Purpose | Best use case |
|---|---|---|
| `StandardScaler` | Mean 0, standard deviation 1 | General feature scaling |
| `scale()` | Direct standardization | Quick transformation |
| `MinMaxScaler` | Scale to a fixed range | Bounded feature values |
| `minmax_scale()` | Direct range scaling | Quick transformation |
| `RobustScaler` | Median and IQR scaling | Data with outliers |
| `robust_scale()` | Direct robust scaling | Quick transformation |
| `LabelEncoder` | Integer encoding | Target labels (y) |
| `OrdinalEncoder` | Integer encoding | Ordered categorical features |
| `OneHotEncoder` | Binary columns | Unordered categorical features |
| `Binarizer` | Threshold-based binary values | Binary features |
| `binarize()` | Direct binarization | Quick transformation |

## Class-based vs functional preprocessing

| Class-based | Functional |
|---|---|
| `StandardScaler` | `scale()` |
| `MinMaxScaler` | `minmax_scale()` |
| `RobustScaler` | `robust_scale()` |
| `Binarizer` | `binarize()` |
| Supports `fit()` and `transform()` | Direct transformation |
| Supports pipelines directly | Not directly a pipeline estimator |
| Suitable for ML projects | Suitable for quick transformations |

## Important best practices

Always split your dataset before fitting preprocessing tools to avoid **data leakage**.

**Correct approach:**

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### Common mistakes to avoid

- Applying `fit_transform()` separately on test data.
- Fitting scalers before splitting the dataset.
- Using LabelEncoder for input features.
- Using OrdinalEncoder without considering category order.
- Assuming RobustScaler removes outliers.
- Unnecessarily scaling features for tree-based models such as Decision Tree and Random Forest.

**Best approach:** Use class-based preprocessing tools with `Pipeline` and `ColumnTransformer` for real-world machine learning projects. They make preprocessing reusable, consistent and less prone to data leakage.
