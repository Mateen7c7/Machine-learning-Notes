# Scikit-Learn Preprocessing

The `sklearn.preprocessing` module provides tools to scale, normalize, encode and transform data before training machine learning models.

## 1. MaxAbsScaler

`MaxAbsScaler` scales each feature by dividing its values by the maximum absolute value of that feature.

- Scales values into the range `[-1, 1]`.
- Preserves zero values and negative signs.
- Does not center the data.

**Formula:**

$$
x'=\frac{x}{\max(|x|)}
$$

**Example:**

```python
from sklearn.preprocessing import MaxAbsScaler

X = [[10, -20],
     [20,  10],
     [40,  40]]

scaler = MaxAbsScaler()

print(scaler.fit_transform(X))
```

**Output:**

```text
[[ 0.25 -0.5 ]
 [ 0.5   0.25]
 [ 1.    1.  ]]
```

**When to use:**
- Sparse datasets.
- Data containing both positive and negative values.
- When you want to preserve zero values.

**Important note:** It is sensitive to outliers.

## 2. maxabs_scale

`maxabs_scale()` is the functional alternative to `MaxAbsScaler`. It performs the same scaling without creating a scaler object.

**Syntax:**

```python
maxabs_scale(X, axis=0)
```

**Example:**

```python
from sklearn.preprocessing import maxabs_scale

X = [[10, -20],
     [20,  10],
     [40,  40]]

print(maxabs_scale(X))
```

**Output:**

```text
[[ 0.25 -0.5 ]
 [ 0.5   0.25]
 [ 1.    1.  ]]
```

**Important parameters:**

| Parameter | Description |
|---|---|
| `axis=0` | Scale each column |
| `axis=1` | Scale each row |

**Best practice:** Prefer `MaxAbsScaler` when working with training data, testing data and pipelines.

## 3. Normalizer

`Normalizer` scales each individual sample (row) to have a unit norm.

Unlike other scalers, it works on rows rather than columns by default.

**Types of normalization:**

| Norm | Description |
|---|---|
| `l1` | Divide by the sum of absolute values |
| `l2` | Divide by the square root of the sum of squared values |
| `max` | Divide by the maximum absolute value |

**Example:**

```python
from sklearn.preprocessing import Normalizer

X = [[3, 4],
     [5, 12]]

normalizer = Normalizer(norm="l2")

print(normalizer.fit_transform(X))
```

**Output:**

```text
[[0.6        0.8       ]
 [0.38461538 0.92307692]]
```

**How the first row is calculated:**

$$
\sqrt{3^2+4^2}=5
$$

$$
[3/5,\ 4/5]=[0.6,\ 0.8]
$$

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 218" width="320"><line x1="40" y1="20" x2="40" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="185" x2="215" y2="185" stroke="currentColor" opacity=".09"/><text x="40" y="200" font-size="10" fill="currentColor" text-anchor="middle">0</text><text x="28" y="189" font-size="10" fill="currentColor" text-anchor="middle">0</text><line x1="72" y1="20" x2="72" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="153" x2="215" y2="153" stroke="currentColor" opacity=".09"/><text x="72" y="200" font-size="10" fill="currentColor" text-anchor="middle">1</text><text x="28" y="157" font-size="10" fill="currentColor" text-anchor="middle">1</text><line x1="104" y1="20" x2="104" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="121" x2="215" y2="121" stroke="currentColor" opacity=".09"/><text x="104" y="200" font-size="10" fill="currentColor" text-anchor="middle">2</text><text x="28" y="125" font-size="10" fill="currentColor" text-anchor="middle">2</text><line x1="136" y1="20" x2="136" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="89" x2="215" y2="89" stroke="currentColor" opacity=".09"/><text x="136" y="200" font-size="10" fill="currentColor" text-anchor="middle">3</text><text x="28" y="93" font-size="10" fill="currentColor" text-anchor="middle">3</text><line x1="168" y1="20" x2="168" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="57" x2="215" y2="57" stroke="currentColor" opacity=".09"/><text x="168" y="200" font-size="10" fill="currentColor" text-anchor="middle">4</text><text x="28" y="61" font-size="10" fill="currentColor" text-anchor="middle">4</text><line x1="200" y1="20" x2="200" y2="185" stroke="currentColor" opacity=".09"/><line x1="40" y1="25" x2="215" y2="25" stroke="currentColor" opacity=".09"/><text x="200" y="200" font-size="10" fill="currentColor" text-anchor="middle">5</text><text x="28" y="29" font-size="10" fill="currentColor" text-anchor="middle">5</text><path d="M40 20 V185 H220" stroke="currentColor" fill="none"/><path d="M40 153 A32 32 0 0 1 72 185" stroke="#16a34a" stroke-dasharray="3 3" fill="none"/><path d="M40 185 L136 57 M126 62 L136 57 L134 69" stroke="#64748b" stroke-width="2.5" fill="none"/><path d="M40 185 L59.2 159.4 M50 163 L59.2 159.4 L58 169" stroke="#16a34a" stroke-width="3" fill="none"/><g fill="currentColor" font-size="12"><text x="145" y="53">(3, 4)</text><text x="110" y="109">Length = 5</text></g><path d="M65 157 L94 144" stroke="#16a34a"/><g fill="#16a34a" font-size="12"><text x="100" y="143">(0.6, 0.8)</text><text x="100" y="159">Length = 1</text></g></svg>

*Normalization changes the vector's length to 1 while preserving its direction.*

**When to use:** Text classification, cosine similarity and document clustering.

**When not to use:** When the original magnitude of a sample is important.

## 4. normalize

`normalize()` is the functional alternative to `Normalizer`.

It directly normalizes the given data without creating an object.

**Example:**

```python
from sklearn.preprocessing import normalize

X = [[3, 4],
     [5, 12]]

print(normalize(X, norm="l2"))
```

**Output:**

```text
[[0.6        0.8       ]
 [0.38461538 0.92307692]]
```

**Important parameters:**

| Parameter | Description |
|---|---|
| `norm` | `l1`, `l2` or `max` |
| `axis=0` | Normalize columns |
| `axis=1` | Normalize rows (default) |

## 5. LabelBinarizer

`LabelBinarizer` converts categorical target labels into binary values (`0` and `1`).

It is mainly used for target variable (`y`) encoding.

**Example:**

```python
from sklearn.preprocessing import LabelBinarizer

y = ["Cat", "Dog", "Bird", "Cat"]

lb = LabelBinarizer()

print(lb.fit_transform(y))
print(lb.classes_)
```

**Output:**

```text
[[0 1 0]
 [0 0 1]
 [1 0 0]
 [0 1 0]]

['Bird' 'Cat' 'Dog']
```

**How it works:**

| Label | Bird | Cat | Dog |
|---|---:|---:|---:|
| Cat | 0 | 1 | 0 |
| Dog | 0 | 0 | 1 |
| Bird | 1 | 0 | 0 |
| Cat | 0 | 1 | 0 |

**Inverse transformation:**

```python
lb.inverse_transform([[0, 1, 0]])
```

```text
['Cat']
```

**Important note:** For binary classification, it produces only one output column.

**Best practice:** Use `LabelBinarizer` for target labels and `OneHotEncoder` for categorical input features.

## 6. label_binarize

`label_binarize()` is the functional alternative to `LabelBinarizer`.

It requires you to explicitly specify the classes and their order.

**Example:**

```python
from sklearn.preprocessing import label_binarize

y = ["Cat", "Dog", "Bird", "Cat"]

print(label_binarize(
    y, classes=["Cat", "Dog", "Bird"]
))
```

**Output:**

```text
[[1 0 0]
 [0 1 0]
 [0 0 1]
 [1 0 0]]
```

**When to use:** When the classes are already known and you want to control their order.

## 7. MultiLabelBinarizer

`MultiLabelBinarizer` encodes multiple labels associated with a single sample.

Unlike `LabelBinarizer`, a sample can belong to multiple classes simultaneously.

**Example:**

```python
from sklearn.preprocessing import MultiLabelBinarizer

y = [
    ["Python", "SQL"],
    ["Java"],
    ["Python", "Java"]
]

mlb = MultiLabelBinarizer()

print(mlb.fit_transform(y))
print(mlb.classes_)
```

**Output:**

```text
[[0 1 1]
 [1 0 0]
 [1 1 0]]

['Java' 'Python' 'SQL']
```

**How it works:**

| Sample | Java | Python | SQL |
|---|---:|---:|---:|
| Python, SQL | 0 | 1 | 1 |
| Java | 1 | 0 | 0 |
| Python, Java | 1 | 1 | 0 |

**When to use:** Movie genres, product tags, multiple disease labels and skill classification.

**Common mistake:** Passing a flat list of strings instead of a nested list.

```python
# Wrong
["Python", "Java"]

# Correct
[["Python"], ["Java"]]
```

## 8. KBinsDiscretizer

`KBinsDiscretizer` converts continuous numerical values into discrete intervals called bins.

For example, ages can be divided into young, middle-aged and older groups.

**Example:**

```python
from sklearn.preprocessing import KBinsDiscretizer

X = [[10], [20], [30], [40], [50], [60]]

kb = KBinsDiscretizer(
    n_bins=3,
    encode="ordinal",
    strategy="uniform"
)

print(kb.fit_transform(X))
```

**Output:**

```text
[[0.]
 [0.]
 [1.]
 [1.]
 [2.]
 [2.]]
```

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 110" width="340"><g stroke="#3b82f6"><rect x="20" y="24" width="100" height="48" fill="#3b82f6" fill-opacity=".15"/></g><rect x="120" y="24" width="100" height="48" fill="#16a34a" fill-opacity=".15" stroke="#16a34a"/><rect x="220" y="24" width="100" height="48" fill="#ea580c" fill-opacity=".15" stroke="#ea580c"/><g font-size="12" text-anchor="middle"><text x="70" y="15" fill="#3b82f6">Bin 0</text><text x="170" y="15" fill="#16a34a">Bin 1</text><text x="270" y="15" fill="#ea580c">Bin 2</text></g><g fill="#3b82f6"><circle cx="20" cy="48" r="4"/><circle cx="80" cy="48" r="4"/></g><g fill="#16a34a"><circle cx="140" cy="48" r="4"/><circle cx="200" cy="48" r="4"/></g><g fill="#ea580c"><circle cx="260" cy="48" r="4"/><circle cx="320" cy="48" r="4"/></g><g fill="currentColor" font-size="11" text-anchor="middle"><text x="20" y="64">10</text><text x="80" y="64">20</text><text x="140" y="64">30</text><text x="200" y="64">40</text><text x="260" y="64">50</text><text x="320" y="64">60</text><text x="20" y="91">10</text><text x="120" y="91">26.67</text><text x="220" y="91">43.33</text><text x="320" y="91">60</text></g></svg>

*Continuous values divided into three equal-width intervals.*

**Important parameters:**

| Parameter | Description |
|---|---|
| `n_bins` | Number of intervals |
| `encode="ordinal"` | Integer bin numbers |
| `encode="onehot"` | Sparse one-hot encoding |
| `encode="onehot-dense"` | Dense one-hot encoding |

**Available strategies:**

| Strategy | Description |
|---|---|
| `uniform` | All bins have equal width |
| `quantile` | Bins have approximately equal numbers of samples |
| `kmeans` | Bins are based on K-Means clustering |

**When to use:** Grouping ages, salaries, prices and numerical ranges.

**Important note:** Discretization may result in information loss.

## 9. PolynomialFeatures

`PolynomialFeatures` generates new features using powers and combinations of existing features.

It helps linear models learn nonlinear relationships.

**Example:**

```python
from sklearn.preprocessing import PolynomialFeatures

X = [[2, 3]]

poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

print(poly.fit_transform(X))
print(poly.get_feature_names_out(["a", "b"]))
```

**Output:**

```text
[[2. 3. 4. 6. 9.]]

['a' 'b' 'a^2' 'a b' 'b^2']
```

**How it works:**

| Feature | Calculation | Value |
|---|---|---:|
| a | 2 | 2 |
| b | 3 | 3 |
| a² | 2 × 2 | 4 |
| ab | 2 × 3 | 6 |
| b² | 3 × 3 | 9 |

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 155" width="320"><g><path d="M15 10 V110 H140" fill="none" stroke="currentColor" opacity=".5"/><path d="M20 105 L135 36" stroke="#dc2626" stroke-width="2" fill="none"/><g fill="#3b82f6"><circle cx="25" cy="105" r="3"/><circle cx="40" cy="101" r="3"/><circle cx="55" cy="94" r="3"/><circle cx="70" cy="83" r="3"/><circle cx="85" cy="69" r="3"/><circle cx="100" cy="50" r="3"/><circle cx="115" cy="29" r="3"/><circle cx="130" cy="9" r="3"/></g><text x="75" y="130" text-anchor="middle" fill="currentColor" font-size="11">Linear regression</text></g><g transform="translate(160 0)"><path d="M15 10 V110 H140" fill="none" stroke="currentColor" opacity=".5"/><path d="M25 105 Q78 104 130 9" stroke="#16a34a" stroke-width="2" fill="none"/><g fill="#3b82f6"><circle cx="25" cy="105" r="3"/><circle cx="40" cy="101" r="3"/><circle cx="55" cy="94" r="3"/><circle cx="70" cy="83" r="3"/><circle cx="85" cy="69" r="3"/><circle cx="100" cy="50" r="3"/><circle cx="115" cy="29" r="3"/><circle cx="130" cy="9" r="3"/></g><text x="75" y="130" text-anchor="middle" fill="currentColor" font-size="11">With polynomial features</text></g></svg>

*Polynomial features allow linear models to fit nonlinear patterns.*

**Important parameters:**

| Parameter | Description |
|---|---|
| `degree` | Maximum polynomial degree |
| `include_bias` | Include a constant column of ones |
| `interaction_only` | Generate interaction features without individual feature powers greater than one |

**When to use:** Polynomial regression and nonlinear relationships.

**Common mistakes:** Using a very high degree can increase the number of features, memory usage and overfitting.

**Best practice:** Start with `degree=2`.

## 10. FunctionTransformer

`FunctionTransformer` allows you to create custom preprocessing transformations using Python or NumPy functions.

**Example: Log transformation**

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer

X = [[0], [9], [99], [999]]

transformer = FunctionTransformer(np.log1p)

print(transformer.fit_transform(X))
```

**Output:**

```text
[[0.        ]
 [2.30258509]
 [4.60517019]
 [6.90775528]]
```

Here, `np.log1p()` calculates:

$$
\log(1+x)
$$

**Example: Custom transformation**

```python
from sklearn.preprocessing import FunctionTransformer

def double(X):
    return X * 2

transformer = FunctionTransformer(double)

X = np.array([[10], [20], [30]])

print(transformer.fit_transform(X))
```

**Output:**

```text
[[20]
 [40]
 [60]]
```

**Important parameters:**

| Parameter | Description |
|---|---|
| `func` | Transformation function |
| `inverse_func` | Reverse transformation function |
| `validate` | Whether to validate input data |
| `kw_args` | Additional function arguments |

**When to use:** Log transformation, square root transformation, custom mathematical operations and custom preprocessing pipelines.

**Best practice:** Use named functions instead of lambda functions when you need to serialize and save your transformer.

## 11. add_dummy_feature

`add_dummy_feature()` adds a constant feature column at the beginning of a dataset.

By default, the constant value is `1`.

**Example:**

```python
from sklearn.preprocessing import add_dummy_feature

X = [[10, 20],
     [30, 40]]

print(add_dummy_feature(X))
```

**Output:**

```text
[[ 1. 10. 20.]
 [ 1. 30. 40.]]
```

**Adding a custom constant value:**

```python
print(add_dummy_feature(X, value=5))
```

**Output:**

```text
[[ 5. 10. 20.]
 [ 5. 30. 40.]]
```

**When to use:** Adding a bias or intercept feature when manually implementing machine learning algorithms.

**Important note:** Most Scikit-Learn linear models automatically handle the intercept using `fit_intercept=True`. Therefore, manually adding a constant column is usually unnecessary.

---

## Quick comparison

| Method | Purpose | Operates on |
|---|---|---|
| `MaxAbsScaler` | Maximum absolute scaling | Columns |
| `maxabs_scale` | Functional scaling | Rows/columns |
| `Normalizer` | Unit norm normalization | Rows |
| `normalize` | Functional normalization | Rows/columns |
| `LabelBinarizer` | Binary target encoding | Target labels |
| `label_binarize` | Functional target encoding | Target labels |
| `MultiLabelBinarizer` | Multiple label encoding | Target labels |
| `KBinsDiscretizer` | Numerical binning | Features |
| `PolynomialFeatures` | Generate additional features | Features |
| `FunctionTransformer` | Custom transformations | Data |
| `add_dummy_feature` | Add constant column | Features |

## Important best practices

- Prefer transformer classes when building machine learning pipelines.
- Fit data-dependent transformers only on training data to avoid data leakage.
- Use `fit_transform()` on training data and `transform()` on testing data.
- Do not confuse feature scaling (columns) with sample normalization (rows).
- Avoid unnecessary preprocessing and excessive polynomial features.
- Use target encoders for target variables and feature encoders for input variables.
