# Scikit-learn Preprocessing Functions

These preprocessing functions help change the distribution of numerical data, encode categorical data, capture nonlinear relationships, and prepare kernel matrices for machine learning models.

| Function | Main purpose |
|---|---|
| `PowerTransformer` | Reduce skewness and stabilize variance |
| `power_transform` | Functional version of PowerTransformer |
| `QuantileTransformer` | Change data into a desired distribution |
| `quantile_transform` | Functional version of QuantileTransformer |
| `TargetEncoder` | Encode categories using target values |
| `SplineTransformer` | Capture nonlinear relationships |
| `KernelCenterer` | Center kernel matrices |

---

## 1. PowerTransformer

`PowerTransformer` transforms numerical data to make its distribution more bell-shaped, reduce skewness and stabilize variance (make the spread of data more consistent).

For example, income data usually contains many people with average salaries and a few people with extremely high salaries.

![Illustration of a power transformation](preprocessing_diagrams/power.svg)

### Example

```python
from sklearn.preprocessing import PowerTransformer

X = [[10], [20], [30], [100], [1000]]

pt = PowerTransformer(method='yeo-johnson')

X_transformed = pt.fit_transform(X)

print(X_transformed)
```

### Important parameters

| Parameter | Description |
|---|---|
| `method='yeo-johnson'` | Supports positive, negative and zero values |
| `method='box-cox'` | Supports strictly positive values only |
| `standardize=True` | Also scales data to mean 0 and variance 1 |
| `copy=True` | Preserves original input data |

### When and why to use it

- When numerical data is highly skewed.
- When large values dominate the smaller values.
- When the spread of numerical data is inconsistent.
- When training models such as Linear Regression, Logistic Regression, SVM or KNN, if transformation improves performance.

**Real-world examples:** Salary, house prices, sales revenue and transaction amounts.

### Important notes and best practices

- Prefer Yeo-Johnson when data contains zero or negative values.
- Additional `StandardScaler` is generally unnecessary when `standardize=True`.
- It does not guarantee a perfectly normal distribution.
- It reduces skewness but does not remove outliers.
- Tree-based models generally do not require this transformation.

---

## 2. power_transform

`power_transform()` performs the same type of transformation as `PowerTransformer`, but uses a simple function instead of creating a reusable transformer object.

### Example

```python
from sklearn.preprocessing import power_transform

X = [[10], [20], [30], [100], [1000]]

X_transformed = power_transform(
    X,
    method='yeo-johnson',
    standardize=True
)

print(X_transformed)
```

### PowerTransformer vs power_transform

| Feature | PowerTransformer | power_transform |
|---|---|---|
| Type | Class | Function |
| Separate fit and transform | Yes | No |
| Reuse learned parameters | Yes | No |
| Pipeline support | Directly supported | Not directly supported |
| Best use | ML projects | Quick data analysis |

**Best approach:** Use `PowerTransformer` for machine learning projects and `power_transform()` for quick experiments or exploratory data analysis (EDA).

**Common mistake:** Applying `power_transform()` separately to training and testing data. This learns different transformation parameters for each dataset.

---

## 3. QuantileTransformer

`QuantileTransformer` transforms numerical data based on the rank or position of values in a distribution.

It can convert data into two types of distributions:

![Uniform and normal distributions](preprocessing_diagrams/distributions.svg)

- **Uniform distribution:** Values are spread across the range 0 to 1.
- **Normal distribution:** Values are transformed toward a bell-shaped distribution.

### How does it work?

Consider the following data:

![Original values — uneven distances; transformed values — based on rank](preprocessing_diagrams/rank.svg)

| Original value | Transformed value |
|---:|---:|
| 10 | 0.00 |
| 20 | 0.25 |
| 30 | 0.50 |
| 100 | 0.75 |
| 1000 | 1.00 |

Notice how the extremely large value `1000` no longer dominates other values.

### Example

```python
from sklearn.preprocessing import QuantileTransformer

X = [[10], [20], [30], [100], [1000]]

qt = QuantileTransformer(
    n_quantiles=5,
    output_distribution='uniform',
    random_state=42
)

X_transformed = qt.fit_transform(X)

print(X_transformed)
```

Output:

```text
[[0.00]
 [0.25]
 [0.50]
 [0.75]
 [1.00]]
```

For a normal distribution:

```python
qt = QuantileTransformer(
    n_quantiles=5,
    output_distribution='normal'
)
```

### Important parameters

| Parameter | Description |
|---|---|
| `n_quantiles=1000` | Number of quantile points used to learn the distribution |
| `output_distribution='uniform'` | Transforms data towards a uniform distribution |
| `output_distribution='normal'` | Transforms data towards a normal distribution |
| `random_state=42` | Helps reproduce results when randomness is involved |

### When and why to use it

- When data contains extreme outliers.
- When data is severely skewed.
- When you want numerical features to follow similar distributions.
- When reducing the effect of extreme values is more important than preserving original distances.

**Real-world examples:** Customer spending, website traffic, property prices and financial transactions.

### Important notes and common mistakes

- Preserves the order of values but changes the distances between them.
- Can distort linear relationships and correlations between features.
- New values beyond the fitted range are mapped to the transformation boundaries.
- It may be less reliable on very small datasets.
- Do not use it when original numerical distances are important.

### PowerTransformer vs QuantileTransformer

| Feature | PowerTransformer | QuantileTransformer |
|---|---|---|
| Transformation method | Mathematical power function | Rank and quantiles |
| Reduces skewness | Yes | Yes |
| Stabilizes variance | Main objective | Not its main objective |
| Handles extreme outliers | Limited | More robust |
| Changes original distances | Yes | Often more strongly |
| Output distribution | More normal-like | Uniform or normal-like |
| Best for | Skewed data | Highly irregular data |

**Best approach:** Try `PowerTransformer` for skewed data first. Consider `QuantileTransformer` when the distribution is extremely irregular or contains extreme outliers.

---

## 4. quantile_transform

`quantile_transform()` is the functional alternative to `QuantileTransformer`.

It performs quantile-based transformation without creating a reusable transformer object.

### Example

```python
from sklearn.preprocessing import quantile_transform

X = [[10], [20], [30], [100], [1000]]

X_transformed = quantile_transform(
    X,
    n_quantiles=5,
    output_distribution='uniform'
)

print(X_transformed)
```

### QuantileTransformer vs quantile_transform

| Feature | QuantileTransformer | quantile_transform |
|---|---|---|
| Type | Class | Function |
| Reusable | Yes | No |
| Separate fit and transform | Yes | No |
| Pipeline support | Directly supported | Not directly supported |
| Best for | ML projects | Quick experiments |

**Best practice:** Prefer `QuantileTransformer` when working with training data, testing data and future predictions.

---

## 5. TargetEncoder

`TargetEncoder` converts categorical values into numerical values using information from the target variable (`y`).

Instead of creating multiple columns like `OneHotEncoder`, it represents categories using target statistics.

### How does it work?

Suppose you want to predict employee salaries.

| City (X) | Salary (y) |
|---|---:|
| Delhi | 30,000 |
| Delhi | 40,000 |
| Mumbai | 60,000 |
| Mumbai | 80,000 |
| Chennai | 50,000 |
| Chennai | 60,000 |

The average salary for each city is:

| Category | Mean target value |
|---|---:|
| Delhi | 35,000 |
| Mumbai | 70,000 |
| Chennai | 55,000 |

These averages illustrate the basic idea behind target encoding. In practice, `TargetEncoder` also uses smoothing and cross-fitting to reduce overfitting.

### Example

```python
from sklearn.preprocessing import TargetEncoder

X = [
    ['Delhi'],
    ['Delhi'],
    ['Mumbai'],
    ['Mumbai'],
    ['Chennai'],
    ['Chennai']
]

y = [30000, 40000, 60000, 80000, 50000, 60000]

te = TargetEncoder(
    target_type='continuous',
    smooth='auto',
    cv=3
)

X_transformed = te.fit_transform(X, y)

print(X_transformed)

# Transform new data
print(te.transform([['Mumbai']]))
```

### Important parameters

| Parameter | Description |
|---|---|
| `target_type='auto'` | Automatically detects target type |
| `target_type='continuous'` | Regression target |
| `target_type='binary'` | Binary classification target |
| `target_type='multiclass'` | Multiclass classification target |
| `smooth='auto'` | Automatically controls smoothing |
| `cv=5` | Number of cross-validation folds |

### When and why to use it

- When categorical features contain many unique categories (high cardinality).
- When categories have a meaningful relationship with the target.
- When OneHotEncoder creates too many columns.
- When you want to reduce the number of generated features.

**Real-world examples:** ZIP codes, product categories, city names, job titles and company names.

### What is smoothing?

Suppose a category appears only once and its target value is extremely high.

Using that value directly may lead to overfitting.

Smoothing combines the category's target average with the overall target average to produce a more reliable value.

### Important notes and best practices

- Available from Scikit-learn version 1.3.
- Supports regression, binary and multiclass classification.
- Unknown categories are encoded using the overall target mean.
- Missing values are treated as a separate category.
- Multiclass classification generates one encoded feature per target class for each input feature.
- Prefer `OneHotEncoder` for features with only a few categories.

### Common mistake: Target leakage

Incorrect:

```python
te.fit(X_train, y_train)
X_train_encoded = te.transform(X_train)
```

Recommended:

```python
X_train_encoded = te.fit_transform(X_train, y_train)

X_test_encoded = te.transform(X_test)
```

`fit_transform()` uses internal cross-fitting, which helps prevent the encoder from directly using a training row's own target value to encode that row.

---

## 6. SplineTransformer

`SplineTransformer` creates new numerical features that help models learn curved or nonlinear relationships.

It is particularly useful when a straight line cannot properly represent the relationship between an input feature and the target.

### Example: Temperature vs electricity consumption

Electricity consumption may be high during winter and summer but low during moderate temperatures.

![Linear model and model with spline features](preprocessing_diagrams/curve.svg)

A regular linear model struggles to capture this relationship. Spline features allow it to learn a curve.

### How does it work?

It divides the feature range into sections using points called **knots** and creates polynomial basis functions across these sections.

![Simplified illustration of overlapping spline basis functions](preprocessing_diagrams/knots.svg)

The model combines these new features to learn a flexible curve.

### Example

```python
from sklearn.preprocessing import SplineTransformer

X = [[10], [20], [30], [40], [50]]

st = SplineTransformer(
    n_knots=3,
    degree=3,
    include_bias=False
)

X_transformed = st.fit_transform(X)

print(X_transformed)
print(X_transformed.shape)
```

Output shape:

```text
(5, 4)
```

One original feature is converted into four spline features.

### Important parameters

| Parameter | Description |
|---|---|
| `n_knots=5` | Number of knots |
| `degree=3` | Polynomial degree |
| `knots='uniform'` | Equally spaced knots |
| `knots='quantile'` | Knots based on data quantiles |
| `include_bias=True` | Includes all spline basis features |
| `extrapolation='constant'` | Controls behavior outside the training range |

### When and why to use it

- When numerical features have nonlinear relationships with the target.
- When linear models are underfitting curved relationships.
- When you want more flexible curves than ordinary polynomial regression.
- When working with seasonal or repeating patterns.

**Real-world examples:** Temperature, age, electricity consumption, time and sales trends.

### SplineTransformer vs PolynomialFeatures

| Feature | SplineTransformer | PolynomialFeatures |
|---|---|---|
| Relationship | Local polynomial curves | Global polynomial terms |
| Flexibility | High | Depends on degree |
| Feature interactions | Not automatic | Supported |
| High-degree instability | Generally lower | Can be high |
| Best for | Smooth, complex curves | Simple polynomial relationships and interactions |

### Important notes and best practices

- Start with `degree=3` and `n_knots=5`.
- Tune the number of knots using cross-validation.
- Too many knots can cause overfitting.
- Too few knots can cause underfitting.
- Use `include_bias=False` when the model already has an intercept.
- Consider `extrapolation='periodic'` for repeating patterns, with the correct period boundaries.
- Generally unnecessary for tree-based models.

---

## 7. KernelCenterer

`KernelCenterer` centers a kernel matrix so that the corresponding data in kernel feature space has a mean of zero.

It is an advanced preprocessing technique mainly used in kernel-based machine learning.

### What is a kernel matrix?

A kernel matrix represents relationships or similarities between data samples.

For example:

**Original kernel matrix**

| | | |
|---:|---:|---:|
| 1 | 2 | 3 |
| 2 | 4 | 6 |
| 3 | 6 | 9 |

Overall mean = 4

**Centered kernel matrix**

| | | |
|---:|---:|---:|
| 1 | 0 | -1 |
| 0 | 0 | 0 |
| -1 | 0 | 1 |

Overall mean = 0

After centering, the training kernel matrix has zero row and column means.

### Example

```python
from sklearn.preprocessing import KernelCenterer
from sklearn.metrics.pairwise import linear_kernel

X = [[1], [2], [3]]

# Generate kernel matrix
K = linear_kernel(X)

# Center kernel matrix
kc = KernelCenterer()

K_centered = kc.fit_transform(K)

print(K_centered)
```

Output:

```text
[[ 1.  0. -1.]
 [ 0.  0.  0.]
 [-1.  0.  1.]]
```

### When and why to use it

- When working with precomputed kernel matrices that require centering.
- When implementing custom kernel-based algorithms.
- When performing kernel-based dimensionality reduction manually.
- When you need to center data in kernel feature space without explicitly generating that feature space.

### Important notes and common mistakes

- Do not apply it directly to ordinary feature data.
- Generate a kernel matrix before using it.
- The training kernel matrix must be square.
- It centers the kernel but does not perform variance scaling.
- `KernelPCA` already performs kernel centering internally.
- Ordinary SVM usage does not generally require manual kernel centering.

For testing data:

```python
K_train = linear_kernel(X_train)
K_test = linear_kernel(X_test, X_train)

kc = KernelCenterer()

K_train_centered = kc.fit_transform(K_train)
K_test_centered = kc.transform(K_test)
```

---

## 8. Which preprocessing function should you use?

| Situation | Recommended function |
|---|---|
| Moderately skewed numerical data | `PowerTransformer` |
| Highly skewed data with extreme outliers | `QuantileTransformer` |
| Need to stabilize variance | `PowerTransformer` |
| Want values distributed between 0 and 1 based on rank | `QuantileTransformer` |
| Quick power transformation for analysis | `power_transform` |
| Quick quantile transformation for analysis | `quantile_transform` |
| Categorical data with many unique categories | `TargetEncoder` |
| Categorical data with few unique categories | `OneHotEncoder` |
| Nonlinear numerical relationships | `SplineTransformer` |
| Centering a kernel matrix | `KernelCenterer` |
| Normally distributed numerical data | `StandardScaler` |
| Scaling with outliers without rank transformation | `RobustScaler` |

## 9. General best practices

Always split your training and testing data before fitting preprocessing transformers.

### Incorrect approach

```python
X = transformer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y)
```

This can cause data leakage.

### Correct approach

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

pt = PowerTransformer()

X_train = pt.fit_transform(X_train)
X_test = pt.transform(X_test)
```

### Best approach: Use Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import Ridge

model = Pipeline([
    ('preprocessing', PowerTransformer()),
    ('model', Ridge())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

Here, `X_train` and `X_test` should be the original, untransformed split data.

Use `ColumnTransformer` when different columns require different preprocessing methods.

## 10. Common mistakes to avoid

| Mistake | How to avoid it |
|---|---|
| Fitting preprocessing before splitting data | Split data first |
| Fitting transformers on testing data | Use only `transform()` |
| Applying multiple unnecessary scalers | Choose based on feature requirements |
| Using Box-Cox with zero or negative values | Use Yeo-Johnson |
| Assuming transformations remove outliers | Handle outliers separately when necessary |
| Target leakage during target encoding | Use `fit_transform()` on training data |
| Using too many spline knots | Tune using cross-validation |
| Applying KernelCenterer to ordinary data | Generate a kernel matrix first |
| Assuming all models require normal distributions | Check model requirements |
| Applying preprocessing blindly | Examine the data and validate model performance |

**Final recommendation:** Do not apply all preprocessing techniques together. Choose them based on your data distribution, feature type, relationship with the target and machine learning algorithm. Compare model performance with and without the transformation using cross-validation.

The examples use small illustrative datasets for easier understanding. The code examples have not been executed here.

**Official documentation:** [Scikit-learn Preprocessing User Guide](https://scikit-learn.org/stable/modules/preprocessing.html)
