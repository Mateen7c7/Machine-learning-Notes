# Scikit-Learn Preprocessing Techniques — When and Why to Use

Choosing the right preprocessing technique depends on:

- Type of data (numerical or categorical).
- Distribution of data and presence of outliers.
- Machine learning algorithm being used.
- Whether the categories have a meaningful order.

## 1. Quick reference table

| Technique | When to use | When to avoid |
|---|---|---|
| `StandardScaler` | Numerical features with different scales | When extreme outliers dominate |
| `scale` | Quick experimentation with standardization | Production pipelines |
| `MinMaxScaler` | When a fixed numerical range is required | Data with extreme outliers |
| `minmax_scale` | Quick range-based scaling | Production pipelines |
| `RobustScaler` | Numerical data containing outliers | When a fixed output range is required |
| `robust_scale` | Quick robust scaling | Production pipelines |
| `LabelEncoder` | Encoding target labels (`y`) | Input features (`X`) |
| `OrdinalEncoder` | Categorical features with meaningful order | Unordered categories in most standard models |
| `OneHotEncoder` | Categorical features without meaningful order | Very high-cardinality features without considering memory |
| `Binarizer` | Converting numerical values into binary decisions | When numerical magnitude is important |
| `binarize` | Quick binary conversion | When a consistent reusable pipeline is preferred |

# Part 1: Numerical preprocessing

## 2. StandardScaler

Transforms features to have a mean of approximately 0 and a standard deviation of 1.

\[
z=\frac{x-\mu}{\sigma}
\]

**Before scaling**

Mean = 50

**After scaling**

Mean = 0

Standardization changes the scale, not the shape of the distribution.

**Example:**

```python
from sklearn.preprocessing import StandardScaler

X = [[10], [20], [30], [40], [50]]

scaler = StandardScaler()
scaler.fit_transform(X)
```

Output (approximately):

```python
[-1.414, -0.707, 0, 0.707, 1.414]
```

**When to use:** Logistic Regression, Ridge, Lasso, SVM, KNN, K-Means, PCA and Neural Networks.

**Why use:** Prevents large-scale features from disproportionately influencing distance calculations, regularization and model optimization.

**Why not use:** Mean and standard deviation are sensitive to extreme outliers. It is generally unnecessary for decision-tree-based models.

**Important notes:**

- Output is not restricted to a fixed range.
- Negative values are possible.
- Data does not need to follow a normal distribution.
- It does not convert data into a normal distribution.
- For sparse matrices, use `with_mean=False` to avoid destroying sparsity.

**Best practice:** Use it as the default numerical scaler for scale-sensitive algorithms when extreme outliers are not a major problem.

---

## 3. MinMaxScaler

Scales features to a specified range, usually 0 to 1.

\[
x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}
\]

| Original values | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| Scaled values | 0 | 0.25 | 0.5 | 0.75 | 1 |

Minimum becomes 0 and maximum becomes 1 on the fitted training data.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit_transform(X)
```

Output:

```python
[0, 0.25, 0.5, 0.75, 1]
```

**When to use:** Neural Networks, bounded numerical features, image pixel normalization and applications requiring a specific range.

**Why use:** Provides a consistent numerical range while preserving the relative spacing between values.

**Why not use:** Extreme minimum or maximum values can compress most observations into a very small range.

**Important notes:**

- Default range is `(0, 1)`.
- You can specify another range, such as `(-1, 1)`.
- Unseen test values can fall outside the fitted range.
- Use `clip=True` if transformed values must remain within the specified range, understanding that clipping loses information.
- It does not remove outliers.

**Best practice:** Use when a bounded scale is genuinely required and extreme outliers are not a major concern.

---

## 4. RobustScaler

Uses the median and interquartile range (IQR) instead of mean and standard deviation.

\[
x'=\frac{x-\text{Median}}{Q_3-Q_1}
\]

Where IQR = 75th percentile − 25th percentile.

```python
from sklearn.preprocessing import RobustScaler

X = [[10], [20], [30], [40], [1000]]

scaler = RobustScaler()
scaler.fit_transform(X)
```

Output:

```python
[-1, -0.5, 0, 0.5, 48.5]
```

**When to use:** Income, salary, property prices, transaction amounts and other numerical data containing significant outliers.

**Why use:** Median and IQR are less sensitive to extreme values.

**Why not use:** It does not limit the output range or remove the influence of outliers on the model itself.

**Important notes:**

- Median becomes approximately 0 with default centering.
- Default `quantile_range=(25, 75)`.
- Outliers remain present after transformation.
- Output may contain large positive or negative values.
- It does not correct skewness.

**Best practice:** Prefer it over StandardScaler when genuine extreme outliers significantly distort the scaling statistics.

## 5. Comparing all three scalers

**Interactive scaler comparison**

Change the extreme value: 1000 (range 50–2000, step 10).

Input: 10, 20, 30, 40, 1000

| Original | Standard | MinMax | Robust |
|---|---|---|---|
| 10 | -0.538 | 0.000 | -1.000 |
| 20 | -0.513 | 0.010 | -0.500 |
| 30 | -0.487 | 0.020 | 0.000 |
| 40 | -0.461 | 0.030 | 0.500 |
| 1000 | 1.999 | 1.000 | 48.500 |

Notice how the extreme value affects StandardScaler and MinMaxScaler, while the first four RobustScaler values remain unchanged in this example.

Reset example

| Property | Standard | MinMax | Robust |
|---|---|---|---|
| Uses | Mean, SD | Min, Max | Median, IQR |
| Outlier sensitivity | High | High | Lower |
| Fixed training range | No | Yes | No |
| Removes outliers | No | No | No |
| Default choice | General ML | Bounded data | Outlier-heavy data |

## 6. Functional alternatives — scale, minmax_scale, robust_scale

These functions perform the same basic transformations as their corresponding classes.

| Function | Equivalent class |
|---|---|
| `scale()` | `StandardScaler()` |
| `minmax_scale()` | `MinMaxScaler()` |
| `robust_scale()` | `RobustScaler()` |
| `binarize()` | `Binarizer()` |

```python
from sklearn.preprocessing import scale

X_scaled = scale(X)
```

**When to use:** Quick experiments, exploratory data analysis and standalone transformations.

**Why use:** Simple syntax and fewer lines of code.

**Why not use:** Scaling functions do not return a fitted transformer that can be reused on future data.

| Feature | Transformer classes | Functions |
|---|---|---|
| `fit()` | Yes | No |
| `transform()` | Yes | No |
| Stores fitted statistics | Yes | No |
| Pipeline integration | Direct | Requires wrapping |
| Reusability | High | Low |
| Production suitability | Recommended | Generally avoid for scaling |

**Best practice:** Prefer transformer classes for machine learning projects.

# Part 2: Categorical preprocessing

## 7. LabelEncoder

Converts target class labels into integers.

```python
from sklearn.preprocessing import LabelEncoder

y = ["Dog", "Cat", "Bird", "Dog"]

encoder = LabelEncoder()
encoder.fit_transform(y)
```

| Original label | Encoded label |
|---|---:|
| Bird | 0 |
| Cat | 1 |
| Dog | 2 |

**When to use:**
- Binary and multiclass classification targets.
- When a classification algorithm requires numerical target labels.

**Why use:** Provides a consistent mapping between class names and integers.

**Why not use:** It is intended for target variables (`y`), not input features (`X`). [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelEncoder.html)

**Important notes:**

- Does not represent meaningful category order.
- Does not support unseen labels during transformation.
- Supports `inverse_transform()` to recover original labels.
- Many Scikit-Learn classifiers already accept string target labels.

**Best practice:** Use LabelEncoder only when target encoding is necessary.

**Common mistake:** Using LabelEncoder on input columns such as city, country or colour.

---

## 8. OrdinalEncoder

Converts categorical input features into integer values.

Best suited to categories with a meaningful order.

| Low | Medium | High |
|---|---|---|
| 0 | 1 | 2 |

Low < Medium < High — meaningful category order

```python
from sklearn.preprocessing import OrdinalEncoder

X = [["Low"], ["High"], ["Medium"]]

encoder = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

encoder.fit_transform(X)
```

Output:

```python
[[0], [2], [1]]
```

**When to use:** Education levels, satisfaction ratings, clothing sizes, experience levels and product quality.

**Why use:**

- Preserves meaningful category order when explicitly specified.
- Does not increase the number of columns.
- Memory efficient.

**Why not use:** Unordered categories may introduce artificial relationships.

For example:

```python
India = 0
USA = 1
Japan = 2
```

These countries do not have a natural numerical order.

**Important notes:**

- Manually specify category order using `categories`.
- Default category ordering may not match the actual meaning.
- Integer encoding can imply equal distances between categories.
- Use `handle_unknown` to manage unseen categories. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html)

**Best practice:** Use for ordered categorical features. For unordered features, prefer OneHotEncoder unless the model explicitly supports categorical integer codes.

---

## 9. OneHotEncoder

Converts categories into separate binary columns.

Original feature

| Colour |
|---|
| Red |
| Blue |
| Green |

After one-hot encoding

| Blue | Green | Red |
|---|---|---|
| 0 | 0 | 1 |
| 1 | 0 | 0 |
| 0 | 1 | 0 |

```python
from sklearn.preprocessing import OneHotEncoder

X = [["Red"], ["Blue"], ["Green"]]

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoder.fit_transform(X)
```

**When to use:** Colour, city, country, department, payment method and product category.

**Why use:** Avoids introducing artificial category order or numerical relationships.

**Why not use:** High-cardinality features can create thousands of columns, increasing memory and computation costs.

**Important parameters:**

| Parameter | Purpose |
|---|---|
| `handle_unknown="ignore"` | Handles unseen categories using all-zero encoding |
| `sparse_output=True` | Reduces memory usage through sparse output |
| `drop="first"` | Removes the first category column |
| `drop="if_binary"` | Drops one column for binary features |
| `min_frequency` | Groups infrequent categories |
| `max_categories` | Limits output categories |

[Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)

**Best practices:**

- Use `handle_unknown="ignore"` as a practical starting point.
- Prefer sparse output for large datasets.
- Use frequency-based grouping for high-cardinality features.
- Do not automatically use `drop="first"` for every model. It can be useful for unregularized linear regression with an intercept, but may introduce asymmetry in regularized models.

# Part 3: Binary preprocessing

## 10. Binarizer

Converts numerical values into 0 or 1 based on a threshold.

\[
x'=
\begin{cases}
1 & x>threshold\\
0 & x\leq threshold
\end{cases}
\]

**Interactive binarization example**

Threshold: 50 (range 0–100, step 5).

| Original | 10 | 30 | 50 | 70 | 90 |
|---|---|---|---|---|---|
| Binary output | 0 | 0 | 0 | 1 | 1 |

Values strictly greater than the threshold become 1. All remaining values become 0.

```python
from sklearn.preprocessing import Binarizer

X = [[10], [30], [50], [70], [90]]

binarizer = Binarizer(threshold=50)
binarizer.fit_transform(X)
```

Output:

```python
[[0], [0], [0], [1], [1]]
```

**When to use:**

- Word presence or absence.
- Purchase made or not made.
- Activity above or below a threshold.
- Binary feature engineering.
- Bernoulli Naive Bayes.

**Why use:** Simplifies numerical information into meaningful binary indicators.

**Why not use:** Original numerical information is lost. For example, 70 and 90 both become 1.

**Important notes:** Default threshold is 0. Binarizer does not learn a threshold from training data.

**Best practice:** Choose thresholds based on domain knowledge or training-data validation. Consider retaining the original feature if its magnitude is also useful.

# Part 4: Which technique should you choose?

## 11. Preprocessing decision flowchart

```mermaid
flowchart TD
 A[Type of data?] --> B[Numerical]
 A --> C[Categorical]
 B --> D{Extreme outliers?}
 D -->|Yes| E[RobustScaler]
 D -->|No| F{Fixed range required?}
 F -->|Yes| G[MinMaxScaler]
 F -->|No| H[StandardScaler]
 C --> I{Meaningful order?}
 I -->|Yes| J[OrdinalEncoder]
 I -->|No| K[OneHotEncoder]
 L[For target labels y] --> M[LabelEncoder]
 N[Need a numerical threshold decision?] --> O[Binarizer]
```

Assumes numerical scaling is required by the chosen model.

## 12. Which ML algorithms require scaling?

| Algorithm | Scaling recommended? | Preferred scaler |
|---|---|---|
| KNN | Strongly recommended | Standard / Robust |
| K-Means | Strongly recommended | Standard / Robust |
| SVM | Strongly recommended | Standard |
| Logistic Regression | Recommended | Standard |
| Linear Regression (OLS) | Optional | Standard |
| Ridge Regression | Recommended | Standard |
| Lasso Regression | Recommended | Standard |
| Elastic Net | Recommended | Standard |
| PCA | Usually recommended | Standard |
| Neural Networks | Recommended | Standard / MinMax |
| Decision Tree | Generally unnecessary | None |
| Random Forest | Generally unnecessary | None |
| XGBoost (tree booster) | Generally unnecessary | None |
| LightGBM | Generally unnecessary | None |
| CatBoost | Generally unnecessary | None |
| Gaussian Naive Bayes | Generally unnecessary | None |
| Multinomial Naive Bayes | Usually unnecessary | Non-negative features |

Tree-based algorithms generally do not require scaling because they primarily split features based on value ordering rather than distance.

# Part 5: Common mistakes and best practices

## 13. Common mistakes to avoid

| Common mistake | Correct approach |
|---|---|
| Scaling before train-test split | Split first, then fit the scaler |
| Using `fit_transform()` on test data | Use only `transform()` |
| Scaling every feature blindly | Select appropriate numerical columns |
| Scaling target classification labels | Use LabelEncoder if necessary |
| Using LabelEncoder on input features | Use OrdinalEncoder or OneHotEncoder |
| Assuming StandardScaler creates normal data | It only changes scale and centre |
| Assuming RobustScaler removes outliers | Handle outliers separately if necessary |
| Assuming MinMaxScaler always outputs 0–1 | Unseen values may exceed the range |
| Ignoring unseen categories | Configure `handle_unknown` |
| Incorrect ordinal category ordering | Explicitly specify categories |
| One-hot encoding unique IDs | Remove or reconsider such features |
| Converting large sparse matrices to dense | Retain sparse output when supported |
| Scaling tree-based models unnecessarily | Skip scaling unless specifically needed |
| Applying multiple scalers sequentially | Select one appropriate scaler |
| Fitting preprocessing before cross-validation | Use Pipeline |

## 14. Prevent data leakage

**Wrong approach:**

```python
scaler = StandardScaler()

X = scaler.fit_transform(X)

# Splitting after scaling causes data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y)
```

**Correct approach:**

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

Always learn preprocessing statistics from training data only.

## 15. Best approach — Pipeline + ColumnTransformer

For real-world datasets containing mixed feature types, use different preprocessing techniques for different columns.

| Feature | Technique |
|---|---|
| Age | StandardScaler |
| Salary with outliers | RobustScaler |
| Education | OrdinalEncoder |
| City | OneHotEncoder |
| Customer ID | Drop |
| Target class | LabelEncoder if required |

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    OrdinalEncoder,
    OneHotEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer([
    ("standard", StandardScaler(), ["Age"]),

    ("robust", RobustScaler(), ["Salary"]),

    ("ordinal", OrdinalEncoder(
        categories=[["School", "Degree", "Masters", "PhD"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ), ["Education"]),

    ("nominal", OneHotEncoder(
        handle_unknown="ignore"
    ), ["City"])

], remainder="drop")

model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

This example assumes missing values have already been appropriately handled. Otherwise, include `SimpleImputer` inside the preprocessing pipelines.

**Why this approach is recommended:**

- Prevents preprocessing leakage during cross-validation.
- Automatically applies appropriate transformations.
- Maintains consistency between training and prediction.
- Simplifies deployment and model maintenance.
- Supports hyperparameter tuning.

# 16. Final cheat sheet

| Situation | Best starting choice |
|---|---|
| General numerical scaling | `StandardScaler` |
| Numerical data with extreme outliers | `RobustScaler` |
| Specific numerical range required | `MinMaxScaler` |
| Ordered categorical features | `OrdinalEncoder` |
| Unordered categorical features | `OneHotEncoder` |
| Classification target encoding | `LabelEncoder` |
| Numerical threshold conversion | `Binarizer` |
| Quick standalone transformations | Functional alternatives |
| Tree-based model numerical features | Usually no scaling |
| Mixed feature types | `ColumnTransformer` |
| Production and cross-validation | `Pipeline` |

**Golden rule:** There is no universally best preprocessing technique. Choose based on the feature type, data distribution and algorithm, then verify your choice using cross-validation.

**Official reference:** [Scikit-Learn Preprocessing Documentation](https://scikit-learn.org/stable/modules/preprocessing.html)
