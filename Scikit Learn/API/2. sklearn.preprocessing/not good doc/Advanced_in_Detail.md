# Scikit-Learn: Choosing the right preprocessing technique

These preprocessing techniques solve different problems. Choose them based on your **data distribution, feature type, model requirements and relationship between features and target**.

## 1. Quick comparison

| Technique | When to use | When to avoid |
|---|---|---|
| `PowerTransformer` | Skewed numerical data and unstable variance | Already symmetric data |
| `power_transform` | Quick, one-time power transformation | Production ML pipelines |
| `QuantileTransformer` | Highly skewed data with extreme outliers | When original distances and linear relationships matter |
| `quantile_transform` | Quick, one-time quantile transformation | Production ML pipelines |
| `TargetEncoder` | High-cardinality categorical features | When target leakage cannot be controlled |
| `SplineTransformer` | Smooth nonlinear relationships | Simple linear relationships or unnecessary feature expansion |
| `KernelCenterer` | Centering precomputed kernel matrices | Ordinary feature matrices |

## 2. `PowerTransformer`

Transforms numerical features to reduce skewness, stabilize variance and make their distribution more Gaussian-like.

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 144" width="680"><rect x="12" y="25" width="13" height="85" fill="#648ac6" rx="1"/><rect x="28" y="49" width="13" height="61" fill="#648ac6" rx="1"/><rect x="44" y="68" width="13" height="42" fill="#648ac6" rx="1"/><rect x="60" y="82" width="13" height="28" fill="#648ac6" rx="1"/><rect x="76" y="92" width="13" height="18" fill="#648ac6" rx="1"/><rect x="92" y="97" width="13" height="13" fill="#648ac6" rx="1"/><rect x="108" y="102" width="13" height="8" fill="#648ac6" rx="1"/><rect x="124" y="106" width="13" height="4" fill="#648ac6" rx="1"/><rect x="202" y="104" width="13" height="6" fill="#279b83" rx="1"/><rect x="218" y="92" width="13" height="18" fill="#279b83" rx="1"/><rect x="234" y="71" width="13" height="39" fill="#279b83" rx="1"/><rect x="250" y="38" width="13" height="72" fill="#279b83" rx="1"/><rect x="266" y="25" width="13" height="85" fill="#279b83" rx="1"/><rect x="282" y="52" width="13" height="58" fill="#279b83" rx="1"/><rect x="298" y="83" width="13" height="27" fill="#279b83" rx="1"/><rect x="314" y="100" width="13" height="10" fill="#279b83" rx="1"/><path d="M8 15 V111 H145 M198 15 V111 H334" stroke="currentColor" opacity=".45" fill="none"/><path d="M156 65 H185 M178 58 L185 65 L178 72" stroke="currentColor" stroke-width="1.5" fill="none"/><g fill="currentColor" font-size="10" text-anchor="middle"><text x="77" y="128">Skewed distribution</text><text x="265" y="128">More symmetric</text></g></svg>

*Illustrative effect of a power transformation.*

### When and why to use

- Numerical features are moderately or heavily skewed.
- Feature variance changes considerably across its range.
- Working with Linear Regression, Logistic Regression, SVM or other models that may benefit from transformed features.

**Examples:** Salary, income, house prices and transaction amounts.

### When and why not to use

- Data is already reasonably symmetric.
- Extreme outliers dominate the distribution.
- Using tree-based models such as Random Forest, where it is generally unnecessary.
- Original feature units and direct coefficient interpretation are important.

### Important parameters

| Parameter | Purpose |
|---|---|
| `method='yeo-johnson'` | Supports positive, negative and zero values |
| `method='box-cox'` | Supports strictly positive values only |
| `standardize=True` | Centers and scales transformed features |
| `copy=True` | Avoids modifying original input |

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method="yeo-johnson")

X_train = pt.fit_transform(X_train)
X_test = pt.transform(X_test)
```

### Best practices and common mistakes

- Prefer Yeo-Johnson for mixed numerical values.
- Use Box-Cox only when all values are greater than zero.
- Avoid unnecessary `StandardScaler` afterward when `standardize=True`.
- Do not assume it guarantees a normal distribution.
- Do not assume that transforming features automatically fixes regression residuals or heteroscedasticity.

[PowerTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html) · [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)

## 3. `power_transform`

Functional alternative to `PowerTransformer`.

```python
from sklearn.preprocessing import power_transform

X_transformed = power_transform(
    X,
    method="yeo-johnson"
)
```

**When to use:** Exploratory data analysis, experiments and quick standalone transformations.

**When not to use:** Model training workflows where the same learned transformation must be applied to future data.

**Best practice:** Prefer `PowerTransformer` because it stores the learned transformation parameters.

**Common mistake:** Calling `power_transform()` separately on training and testing data, which learns different transformations for each dataset.

---

## 4. `QuantileTransformer`

Transforms numerical features using their ranks and estimated cumulative distribution.

It maps features toward either a uniform or normal distribution.

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 132" width="680"><rect x="8" y="22" width="10" height="73" fill="#648ac6" rx="1"/><rect x="21" y="43" width="10" height="52" fill="#648ac6" rx="1"/><rect x="34" y="65" width="10" height="30" fill="#648ac6" rx="1"/><rect x="47" y="76" width="10" height="19" fill="#648ac6" rx="1"/><rect x="60" y="86" width="10" height="9" fill="#648ac6" rx="1"/><rect x="73" y="90" width="10" height="5" fill="#648ac6" rx="1"/><rect x="86" y="93" width="10" height="2" fill="#648ac6" rx="1"/><rect x="125" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="138" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="151" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="164" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="177" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="190" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="203" y="50" width="10" height="45" fill="#279b83" rx="1"/><rect x="242" y="88" width="10" height="7" fill="#279b83" rx="1"/><rect x="255" y="72" width="10" height="23" fill="#279b83" rx="1"/><rect x="268" y="44" width="10" height="51" fill="#279b83" rx="1"/><rect x="281" y="17" width="10" height="78" fill="#279b83" rx="1"/><rect x="294" y="44" width="10" height="51" fill="#279b83" rx="1"/><rect x="307" y="72" width="10" height="23" fill="#279b83" rx="1"/><rect x="320" y="88" width="10" height="7" fill="#279b83" rx="1"/><path d="M4 95 H101 M121 95 H218 M238 95 H335" stroke="currentColor" opacity=".5"/><g fill="currentColor" font-size="10" text-anchor="middle"><text x="51" y="112">Original</text><text x="169" y="112">Uniform</text><text x="285" y="112">Normal</text></g></svg>

*Two possible output distributions.*

### When and why to use

- Data contains extreme outliers.
- Data is highly skewed or has an irregular distribution.
- Power transformations are insufficient.
- Reducing the influence of extreme numerical values is important.

**Examples:** Wealth, transaction amounts and website traffic.

### When and why not to use

- Original distances between observations are important.
- Original linear correlations need to be preserved.
- The dataset is too small to estimate quantiles reliably.
- Future data frequently falls outside the training range.

### Important parameters

| Parameter | Purpose |
|---|---|
| `n_quantiles=1000` | Number of quantile landmarks |
| `output_distribution='uniform'` | Maps values toward the range 0–1 |
| `output_distribution='normal'` | Maps values toward a standard normal distribution |
| `subsample` | Limits samples used to estimate quantiles |
| `random_state=42` | Improves reproducibility |

```python
from sklearn.preprocessing import QuantileTransformer

qt = QuantileTransformer(
    output_distribution="normal",
    n_quantiles=1000,
    random_state=42
)

X_train = qt.fit_transform(X_train)
X_test = qt.transform(X_test)
```

### Best practices and common mistakes

- Select `n_quantiles` according to training dataset size.
- Remember that it preserves ordering but changes numerical distances.
- Values beyond the fitted training range are mapped to output boundaries.
- It reduces outlier influence but does not remove outliers.
- Avoid using it automatically on every numerical feature.
- Compare it with `PowerTransformer` and `RobustScaler` using cross-validation.

[QuantileTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html) · [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)

## 5. `quantile_transform`

Functional alternative to `QuantileTransformer`.

```python
from sklearn.preprocessing import quantile_transform

X_transformed = quantile_transform(
    X,
    output_distribution="normal",
    random_state=42
)
```

**When to use:** Quick experiments and standalone data analysis.

**When not to use:** Production systems and train-test preprocessing workflows.

**Best practice:** Prefer `QuantileTransformer` for reusable transformations and pipelines.

**Common mistake:** Applying it to the entire dataset before splitting, causing data leakage.

---

## 6. `TargetEncoder`

Converts categorical features into numerical values using statistics calculated from the target variable.

**Example:** Predicting salary based on city.

| City | Average salary | Simplified encoding |
|---|---:|---:|
| Bangalore | 80,000 | 80000 |
| Hyderabad | 65,000 | 65000 |
| Chennai | 60,000 | 60000 |

Actual target encoding also considers smoothing to reduce overfitting.

### When and why to use

- Categorical features have many unique categories (high cardinality).
- One-hot encoding generates too many columns.
- Categories have meaningful relationships with the target.
- Working on supervised classification or regression problems.

**Examples:** City, ZIP code, product category and company name.

### When and why not to use

- Low-cardinality features — prefer `OneHotEncoder`.
- Unsupervised learning — no target variable is available.
- Unique identifiers such as transaction IDs.
- Categories contain very few observations, making target statistics unreliable.

### Important parameters

| Parameter | Purpose |
|---|---|
| `target_type='auto'` | Automatically identifies target type |
| `smooth='auto'` | Controls smoothing to reduce overfitting |
| `cv=5` | Controls internal cross-fitting folds |

```python
from sklearn.preprocessing import TargetEncoder

te = TargetEncoder(smooth="auto", cv=5)

X_train_encoded = te.fit_transform(X_train, y_train)
X_test_encoded = te.transform(X_test)
```

### Important notes

- Supports regression, binary classification and multiclass classification.
- Unknown categories are encoded using the overall training target mean.
- Missing categorical values are treated as a category.
- Multiclass classification can generate multiple output columns per feature.
- Introduced in Scikit-Learn 1.3.

### Best practices and common mistakes

**Always prefer:**

```python
te.fit_transform(X_train, y_train)
```

**Avoid for training data:**

```python
te.fit(X_train, y_train).transform(X_train)
```

The first approach uses internal cross-fitting, which reduces target leakage and overfitting.

Never use testing target values for encoding. For time-series or grouped data, ensure the encoding strategy respects temporal or group boundaries. [TargetEncoder documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) · [Internal cross-fitting example](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html)

---

## 7. `SplineTransformer`

Generates B-spline features, allowing linear models to learn smooth nonlinear relationships.

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 185" width="680"><path d="M35 15 V150 H325" stroke="currentColor" opacity=".6" fill="none"/><circle cx="45" cy="132" r="3.5" fill="#8c929b"/><circle cx="60" cy="126" r="3.5" fill="#8c929b"/><circle cx="80" cy="114" r="3.5" fill="#8c929b"/><circle cx="100" cy="91" r="3.5" fill="#8c929b"/><circle cx="120" cy="61" r="3.5" fill="#8c929b"/><circle cx="140" cy="47" r="3.5" fill="#8c929b"/><circle cx="160" cy="36" r="3.5" fill="#8c929b"/><circle cx="180" cy="49" r="3.5" fill="#8c929b"/><circle cx="200" cy="58" r="3.5" fill="#8c929b"/><circle cx="220" cy="85" r="3.5" fill="#8c929b"/><circle cx="240" cy="108" r="3.5" fill="#8c929b"/><circle cx="260" cy="118" r="3.5" fill="#8c929b"/><circle cx="280" cy="130" r="3.5" fill="#8c929b"/><circle cx="302" cy="135" r="3.5" fill="#8c929b"/><path d="M40 91 L310 85" fill="none" stroke="#d97736" stroke-width="2" stroke-dasharray="5 4"/><path d="M40 138 C90 135 105 45 155 43 S220 121 310 137" fill="none" stroke="#279b83" stroke-width="2.8"/><path d="M95 150 V156" stroke="currentColor"/><path d="M155 150 V156" stroke="currentColor"/><path d="M215 150 V156" stroke="currentColor"/><path d="M275 150 V156" stroke="currentColor"/><g fill="currentColor" font-size="10"><text x="8" y="12">Target</text><text x="155" y="175">Input feature</text></g></svg>

- Linear fit
- Spline-based fit
- Observations

### When and why to use

- Features have smooth nonlinear relationships with the target.
- Linear Regression cannot capture curved patterns.
- High-degree polynomial features cause instability.
- Modeling periodic or seasonal patterns.

**Examples:** Temperature vs electricity consumption, age vs salary, time vs sales.

### When and why not to use

- Relationships are already linear.
- Using models that already capture nonlinear patterns, such as Random Forest.
- Dataset is very small relative to the generated features.
- Feature interactions are the main requirement.

### Important parameters

| Parameter | Purpose |
|---|---|
| `n_knots=5` | Controls curve flexibility |
| `degree=3` | Cubic splines |
| `knots='uniform'` | Equally spaced knots |
| `knots='quantile'` | Knots based on data quantiles |
| `include_bias=False` | Avoids redundant intercept representation |
| `extrapolation='constant'` | Constant behavior beyond fitted boundaries |
| `extrapolation='periodic'` | Supports repeating patterns |

```python
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    SplineTransformer(
        n_knots=5,
        degree=3,
        include_bias=False
    ),
    Ridge(alpha=1.0)
)

model.fit(X_train, y_train)
```

### Best practices and common mistakes

- Start with `degree=3` and `n_knots=5`.
- Tune the number of knots using cross-validation.
- Too many knots can cause overfitting.
- Too few knots can cause underfitting.
- Prefer regularized models such as Ridge.
- Use periodic splines for cyclic features such as hours or months, with appropriate period boundaries.
- Remember that splines do not automatically generate interactions between different features.

[SplineTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html) · [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)

---

## 8. `KernelCenterer`

Centers a kernel matrix in its corresponding feature space without explicitly calculating the mapped features.

### When and why to use

- Working with precomputed kernel matrices.
- Implementing custom kernel-based algorithms.
- Implementing kernel PCA manually.
- A kernel algorithm requires centered feature-space representations.

### When and why not to use

- Working with ordinary numerical feature matrices.
- Performing standard feature scaling.
- Using ordinary PCA — it centers features internally.
- Using Scikit-Learn's `KernelPCA` — it centers kernels internally.
- Using standard SVM workflows that do not require explicit kernel centering.

### Example

```python
from sklearn.preprocessing import KernelCenterer
from sklearn.metrics.pairwise import rbf_kernel

# Generate kernel matrices
K_train = rbf_kernel(X_train, X_train)
K_test = rbf_kernel(X_test, X_train)

# Center kernel matrices
kc = KernelCenterer()

K_train_centered = kc.fit_transform(K_train)
K_test_centered = kc.transform(K_test)
```

### Important notes

| Matrix | Required shape |
|---|---|
| Training kernel | `(n_train, n_train)` |
| Testing kernel | `(n_test, n_train)` |

### Best practices and common mistakes

- Fit only on the training kernel matrix.
- Do not pass raw features directly.
- Do not fit separate centerers for testing data.
- Do not confuse kernel centering with standardization.
- Be aware that kernel matrices can require substantial memory for large datasets.

[KernelCenterer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KernelCenterer.html) · [KernelPCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html)

---

## 9. PowerTransformer vs QuantileTransformer

| Property | PowerTransformer | QuantileTransformer |
|---|---|---|
| Method | Mathematical power function | Rank-based transformation |
| Skewness reduction | Good | Strong |
| Extreme outlier handling | Limited | Better |
| Output distribution | Approximately Gaussian | Uniform or approximately normal |
| Distance distortion | Generally less | Generally more |
| Preserves ordering | Yes | Yes, with possible ties |
| Small datasets | Generally more suitable | Quantile estimates may be unreliable |
| Unseen extreme values | No fixed training-range clipping | Clipped to output boundaries |
| Transformation type | Parametric | Nonparametric |

**Best approach:** Start with `PowerTransformer` for skewed numerical data. Consider `QuantileTransformer` when extreme outliers or irregular distributions remain problematic.

If you only need robust scaling while preserving distribution shape, prefer `RobustScaler`.

## 10. Model-wise recommendations

| Model | Recommended preprocessing options |
|---|---|
| Linear Regression | Power, Spline |
| Logistic Regression | Power, Spline, Target |
| Ridge / Lasso | Power, Spline, Target |
| SVM | Power, Quantile |
| KNN | Power or Quantile, depending on distance requirements |
| K-Means | Power or Quantile, depending on cluster geometry |
| Decision Tree | Target, if categorical encoding is needed |
| Random Forest | Target, if categorical encoding is needed |
| Gradient Boosting | Target, if categorical encoding is needed |
| Neural Networks | Power, Quantile, Target |
| Custom kernel algorithms | KernelCenterer |

These are candidate techniques, not mandatory requirements. Choose based on validation performance.

## 11. Which technique should I choose?

**Identify your preprocessing problem**

| | | |
|---|:---:|---|
| Skewed numerical features | → | PowerTransformer |
| Extreme outliers or irregular distribution | → | QuantileTransformer |
| High-cardinality categorical features | → | TargetEncoder |
| Smooth nonlinear feature-target relationship | → | SplineTransformer |
| Precomputed kernel requires centering | → | KernelCenterer |
| Quick standalone data exploration | → | power_transform / quantile_transform |

## 12. General best practices

- Always split training and testing data before fitting preprocessing techniques.
- Prefer transformer classes over standalone functions.
- Use `Pipeline` to prevent data leakage during cross-validation.
- Use `ColumnTransformer` to apply different transformations to different columns.
- Handle missing values appropriately.
- Check distributions before and after transformations.
- Compare model performance with and without preprocessing.
- Save the fitted pipeline for production predictions.

## 13. Common mistakes to avoid

| Mistake | Correct approach |
|---|---|
| Fitting on the entire dataset | Fit only on training data |
| Fitting separately on test data | Use `transform()` |
| Applying transformations to every column | Select relevant columns |
| Using Box-Cox with zero or negative values | Use Yeo-Johnson |
| Excessive transformation of features | Apply only necessary preprocessing |
| Target leakage during encoding | Use cross-fitting |
| Too many spline knots | Tune using cross-validation |
| Forcing all features to be normally distributed | Transform only when beneficial |
| Scaling tree-based models unnecessarily | Keep original numerical features as the baseline |
| Passing raw features to KernelCenterer | Generate a kernel matrix first |

**Most important rule:** Machine learning models do not universally require normally distributed features. Always choose preprocessing based on the data, model assumptions and cross-validation performance rather than distribution shape alone.
