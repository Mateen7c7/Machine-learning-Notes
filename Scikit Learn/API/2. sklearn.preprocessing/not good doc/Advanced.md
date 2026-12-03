# Scikit-Learn Preprocessing Techniques

These preprocessing techniques help transform raw data into a more suitable format for machine learning models.

## 1. PowerTransformer

`PowerTransformer` transforms skewed numerical data into a more normal (bell-shaped) distribution and helps stabilize variance.

<svg viewBox="0 0 340 137" width="100%" xmlns="http://www.w3.org/2000/svg">
<g><text x="78" y="15" font-size="11" fill="currentColor" text-anchor="middle">Before transformation</text><path d="M12 30 V110 H151" stroke="currentColor" opacity=".5" fill="none"/><path d="M13 110 C20 108 23 35 40 35 C65 35 53 87 94 100 Q120 108 150 109 L150 110 Z" fill="#64748b" fill-opacity=".17" stroke="#64748b" stroke-width="2"/><text x="81" y="130" font-size="10" text-anchor="middle" fill="currentColor">Right-skewed</text></g>
<g transform="translate(184,0)"><text x="78" y="15" font-size="11" fill="currentColor" text-anchor="middle">After transformation</text><path d="M12 30 V110 H151" stroke="currentColor" opacity=".5" fill="none"/><path d="M13 110 C40 110 42 39 81 35 C120 39 122 110 150 110 Z" fill="#16a34a" fill-opacity=".14" stroke="#16a34a" stroke-width="2"/><text x="81" y="130" font-size="10" text-anchor="middle" fill="currentColor">Approximately normal</text></g><path d="M163 72 H179 M173 66 L179 72 L173 78" stroke="currentColor" stroke-width="1.5" fill="none"/>
</svg>

**Available methods:**

| Method | Supported values |
|---|---|
| `yeo-johnson` (default) | Positive, negative and zero |
| `box-cox` | Strictly positive values only |

**Example:**

```python
from sklearn.preprocessing import PowerTransformer

X = [[10], [20], [30], [100], [500]]

pt = PowerTransformer(method='yeo-johnson')

X_transformed = pt.fit_transform(X)

print(X_transformed)
```

**When to use:** Skewed numerical features such as salary, income, sales and property prices.

**Important:** It also standardizes the data to zero mean and unit variance by default.

## 2. power_transform

`power_transform()` is the functional alternative to `PowerTransformer`. It performs the same transformation without explicitly creating a transformer object.

```python
from sklearn.preprocessing import power_transform

X = [[10], [20], [30], [100], [500]]

X_transformed = power_transform(
    X, method='yeo-johnson'
)

print(X_transformed)
```

**When to use:** Quick transformations and exploratory data analysis (EDA).

**Best practice:** Prefer `PowerTransformer` when working with training data, testing data and pipelines.

## 3. QuantileTransformer

`QuantileTransformer` transforms numerical data based on the rank and distribution of values. It reduces the influence of outliers.

It supports two output distributions:

<svg viewBox="0 0 160 100" width="45%" xmlns="http://www.w3.org/2000/svg"><path d="M15 10 V85 H150" stroke="currentColor" opacity=".5" fill="none"/>
<rect x="20" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="32" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="44" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="56" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="68" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="80" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="92" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="104" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="116" y="28" width="10" height="56" fill="#64748b" opacity=".8"/><rect x="128" y="28" width="10" height="56" fill="#64748b" opacity=".8"/>
</svg>

**Uniform distribution**

Values distributed between 0 and 1.

<svg viewBox="0 0 160 100" width="45%" xmlns="http://www.w3.org/2000/svg"><path d="M15 10 V85 H150" stroke="currentColor" opacity=".5" fill="none"/>
<rect x="20" y="80" width="10" height="5" fill="#16a34a" opacity=".7"/><rect x="32" y="73" width="10" height="12" fill="#16a34a" opacity=".7"/><rect x="44" y="58" width="10" height="27" fill="#16a34a" opacity=".7"/><rect x="56" y="38" width="10" height="47" fill="#16a34a" opacity=".7"/><rect x="68" y="15" width="10" height="70" fill="#16a34a" opacity=".7"/><rect x="80" y="15" width="10" height="70" fill="#16a34a" opacity=".7"/><rect x="92" y="38" width="10" height="47" fill="#16a34a" opacity=".7"/><rect x="104" y="58" width="10" height="27" fill="#16a34a" opacity=".7"/><rect x="116" y="73" width="10" height="12" fill="#16a34a" opacity=".7"/><rect x="128" y="80" width="10" height="5" fill="#16a34a" opacity=".7"/>
</svg>

**Normal distribution**

Values follow a bell-shaped distribution.

**Example:**

```python
from sklearn.preprocessing import QuantileTransformer

X = [[10], [20], [30], [100], [500]]

qt = QuantileTransformer(
    n_quantiles=5,
    output_distribution='uniform'
)

print(qt.fit_transform(X))
```

**Output:**

```python
[[0.00],
 [0.25],
 [0.50],
 [0.75],
 [1.00]]
```

**When to use:** Highly skewed data or numerical features containing extreme outliers.

**Important:** It may change the original distances and linear relationships between values. [Scikit-Learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html)

## 4. quantile_transform

`quantile_transform()` is the functional alternative to `QuantileTransformer`. It directly transforms data without explicitly creating a transformer object.

```python
from sklearn.preprocessing import quantile_transform

X = [[10], [20], [30], [100], [500]]

X_transformed = quantile_transform(
    X,
    n_quantiles=5,
    output_distribution='uniform'
)

print(X_transformed)
```

**Output:**

```python
[[0.00],
 [0.25],
 [0.50],
 [0.75],
 [1.00]]
```

**Best practice:** Prefer `QuantileTransformer` for machine learning pipelines and `quantile_transform()` for quick analysis.

## 5. TargetEncoder

`TargetEncoder` converts categorical values into numerical values using statistics from the target variable, generally a smoothed target mean.

For example, encoding cities based on salary:

**Original data**

| City | Salary |
|---|---:|
| Delhi | 30000 |
| Delhi | 50000 |
| Mumbai | 60000 |
| Mumbai | 80000 |

**Basic target mean**

| City | Encoding |
|---|---:|
| Delhi | 40000 |
| Mumbai | 70000 |

**Example:**

```python
from sklearn.preprocessing import TargetEncoder

X = [['Delhi'], ['Delhi'],
     ['Mumbai'], ['Mumbai']]

y = [30000, 50000, 60000, 80000]

te = TargetEncoder(
    target_type='continuous',
    smooth=0,
    cv=2
)

X_transformed = te.fit_transform(X, y)

print(X_transformed)
```

**When to use:** Categorical features with many unique categories, such as cities, product IDs and PIN codes.

**Important:**

- Requires both `X` and `y`.
- Use `fit_transform()` for training data because it uses internal cross-fitting to reduce target leakage.
- Actual training encodings may differ from the simple target means shown above.
- Available from Scikit-Learn 1.3. [Scikit-Learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)

## 6. SplineTransformer

`SplineTransformer` creates multiple nonlinear features from an existing numerical feature using smooth, piecewise polynomial functions called B-splines.

It helps simple linear models learn complex, curved relationships.

<svg viewBox="0 0 340 170" width="100%" xmlns="http://www.w3.org/2000/svg">
<path d="M32 15 V140 H325" stroke="currentColor" opacity=".6" fill="none"/>
<path d="M90 15 V140 M165 15 V140 M240 15 V140" stroke="currentColor" stroke-dasharray="4 4" opacity=".25"/>
<path d="M32 116 L320 35" stroke="#64748b" stroke-width="2" stroke-dasharray="6 4" fill="none"/>
<path d="M32 125 C75 130 85 40 130 48 S185 123 230 75 S280 18 320 40" stroke="#16a34a" stroke-width="2.8" fill="none"/>
<circle cx="43" cy="124" r="3.5" fill="#64748b"/>
<circle cx="72" cy="102" r="3.5" fill="#64748b"/>
<circle cx="103" cy="59" r="3.5" fill="#64748b"/>
<circle cx="132" cy="45" r="3.5" fill="#64748b"/>
<circle cx="160" cy="75" r="3.5" fill="#64748b"/>
<circle cx="190" cy="96" r="3.5" fill="#64748b"/>
<circle cx="220" cy="87" r="3.5" fill="#64748b"/>
<circle cx="250" cy="50" r="3.5" fill="#64748b"/>
<circle cx="280" cy="30" r="3.5" fill="#64748b"/>
<circle cx="310" cy="38" r="3.5" fill="#64748b"/>
<text x="90" y="154" font-size="10" fill="currentColor" text-anchor="middle">Knot</text>
<text x="165" y="154" font-size="10" fill="currentColor" text-anchor="middle">Knot</text>
<text x="240" y="154" font-size="10" fill="currentColor" text-anchor="middle">Knot</text>
</svg>

- Linear fit
- Spline-based fit

Illustration of how spline features help a model learn curved relationships.

**Example:**

```python
from sklearn.preprocessing import SplineTransformer

X = [[10], [20], [30], [40], [50]]

st = SplineTransformer(
    n_knots=3,
    degree=3
)

X_transformed = st.fit_transform(X)

print(X_transformed.shape)
```

**Output:**

```python
(5, 5)
```

One original feature is transformed into five spline features.

**Important parameters:**

| Parameter | Description |
|---|---|
| `n_knots` | Number of knot positions |
| `degree` | Polynomial degree |
| `include_bias` | Whether to retain all basis features |

**When to use:** Nonlinear regression, temperature prediction, sales forecasting and curved relationships.

**Common mistake:** Using too many knots may cause overfitting. [Scikit-Learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html)

## 7. KernelCenterer

`KernelCenterer` centers a kernel matrix in its implicit feature space. A kernel matrix represents similarities between data samples.

It is mainly used in kernel-based machine learning algorithms.

**Example:**

```python
from sklearn.preprocessing import KernelCenterer
from sklearn.metrics.pairwise import linear_kernel

X = [[1], [2], [3]]

# Create kernel matrix
K = linear_kernel(X)

# Center kernel matrix
kc = KernelCenterer()
K_centered = kc.fit_transform(K)

print(K_centered)
```

**Original kernel matrix:**

```python
[[1, 2, 3],
 [2, 4, 6],
 [3, 6, 9]]
```

**Centered kernel matrix:**

```python
[[ 1, 0, -1],
 [ 0, 0,  0],
 [-1, 0,  1]]
```

**When to use:** Custom kernel-based algorithms and Kernel PCA.

**Important:** It accepts a kernel matrix, not ordinary feature data. Scikit-Learn's `KernelPCA` already performs kernel centering internally.

---

## Quick comparison

| Technique | Best used for |
|---|---|
| `PowerTransformer` | Reducing skewness |
| `power_transform` | Quick power transformation |
| `QuantileTransformer` | Extreme outliers and distribution mapping |
| `quantile_transform` | Quick quantile transformation |
| `TargetEncoder` | High-cardinality categorical features |
| `SplineTransformer` | Learning nonlinear relationships |
| `KernelCenterer` | Centering kernel matrices |

## Important best practices

- Split training and testing data before fitting any transformer.
- Use `fit_transform()` on training data.
- Use `transform()` on testing data.
- Prefer transformer classes over functional alternatives in production.
- Use `Pipeline` and `ColumnTransformer` to prevent data leakage.
- Do not apply every transformation blindly; choose based on the data distribution and model requirements.

**Official documentation:** [Scikit-Learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
