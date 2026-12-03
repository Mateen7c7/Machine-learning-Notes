# Scikit-Learn Preprocessing Techniques — When, Why and Why Not

All these techniques are available in the `sklearn.preprocessing` module. Each solves a different preprocessing problem, and choosing the wrong technique can negatively affect model performance.

## 1. Quick decision guide

| Technique | When to use |
|---|---|
| `MaxAbsScaler` | Scale numerical features while preserving sparsity |
| `maxabs_scale` | Perform one-time maximum absolute scaling |
| `Normalizer` | Make individual samples have unit norm |
| `normalize` | Perform one-time sample normalization |
| `LabelBinarizer` | Encode binary or multiclass target labels |
| `label_binarize` | Binarize target labels with predefined classes |
| `MultiLabelBinarizer` | Encode multiple target labels per sample |
| `KBinsDiscretizer` | Convert continuous numerical values into categories |
| `PolynomialFeatures` | Capture nonlinear relationships and feature interactions |
| `FunctionTransformer` | Apply custom transformations |
| `add_dummy_feature` | Manually add an intercept or constant column |

## 2. MaxAbsScaler

Scales each feature (column) by dividing its values by the maximum absolute value of that feature.

$$
x'=\frac{x}{\max(|X|)}
$$

**Example: Feature scaling**

| Before scaling | After scaling |
|---:|---:|
| -20 | -0.5 |
| -10 | -0.25 |
| 0 | 0 |
| 10 | 0.25 |
| 40 | 1 |

Maximum absolute value = 40. Zeros and negative signs are preserved.

```python
from sklearn.preprocessing import MaxAbsScaler

scaler = MaxAbsScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

**When and why to use:**
- Sparse datasets containing many zeros.
- Data containing positive and negative values.
- When preserving zeros and existing feature distributions is important.
- When scaling sparse features for SVM, KNN or linear models.

**When and why not to use:**
- Data containing extreme outliers because the maximum value controls scaling.
- When zero mean and unit variance are required — use `StandardScaler`.
- When outliers are significant — consider `RobustScaler` for suitable dense data.

**Important notes & best practices:**
- Training values lie between -1 and 1.
- Unseen test values can exceed this range.
- Does not perform mean centering.
- Preserves sparsity.
- Never fit a separate scaler on test data.

## 3. maxabs_scale

Functional alternative to `MaxAbsScaler`.

```python
from sklearn.preprocessing import maxabs_scale

X_scaled = maxabs_scale(X, axis=0)
```

**When to use:** Quick experiments, exploratory data analysis and standalone transformations.

**Why to use:** No need to create a scaler object.

**When not to use:** Production ML pipelines or when training and testing datasets must share the same scaling parameters.

**Important notes:**
- `axis=0`: Column-wise scaling.
- `axis=1`: Row-wise scaling.
- Does not retain learned scaling parameters for future datasets.

**Common mistake:** Applying `maxabs_scale()` separately to training and testing datasets.

**Best approach:** Prefer `MaxAbsScaler` for actual model training and deployment.

## 4. Normalizer

Scales each sample (row) independently to have a unit norm.

Unlike feature scalers, it focuses on the direction of a sample rather than its overall magnitude.

```mermaid
flowchart LR
 A["[3, 4]"] --> C["[0.6, 0.8] — Unit length = 1"]
 B["[6, 8]"] --> C
```

Both [3, 4] and [6, 8] become [0.6, 0.8] after L2 normalization. Direction is preserved, but magnitude is lost.

```python
from sklearn.preprocessing import Normalizer

normalizer = Normalizer(norm="l2")
X_normalized = normalizer.fit_transform(X)
```

**Types of normalization:**

| Norm | Operation |
|---|---|
| `l1` | Sum of absolute values becomes 1 |
| `l2` | Euclidean length becomes 1 |
| `max` | Maximum absolute value becomes 1 |

**When and why to use:**
- Text classification and document clustering.
- Cosine similarity.
- Information retrieval and vector-based recommendation systems.
- When relative proportions matter more than absolute values.

**When and why not to use:**
- Salary, house price or sales datasets where magnitude carries important information.
- When individual columns require scaling.
- When features have unrelated units and row normalization has no meaningful interpretation.

**Important notes & best practices:**
- Works row-wise, not column-wise.
- Does not learn dataset statistics.
- All-zero rows remain zero.
- Supports sparse matrices.
- `l2` is generally preferred for cosine-similarity applications. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.Normalizer.html)

**Common mistake:** Confusing `Normalizer` with `StandardScaler`.

## 5. normalize

Functional alternative to `Normalizer`.

```python
from sklearn.preprocessing import normalize

X_normalized = normalize(X, norm="l2", axis=1)
```

**When to use:** One-time normalization of vectors, embeddings or documents.

**Why to use:** Simple and convenient without creating a transformer object.

**When not to use:** When preprocessing needs to be integrated into a reusable ML pipeline.

**Important notes:**
- `axis=1`: Row-wise normalization (default).
- `axis=0`: Column-wise normalization.
- `return_norm=True` can return original norms along with normalized data, subject to sparse-input limitations.
- Row-wise normalization can safely operate independently on training and testing samples because it does not learn dataset statistics.

**Best approach:** Use `Normalizer` inside pipelines and `normalize` for standalone operations.

## 6. LabelBinarizer

Converts binary or multiclass target labels (`y`) into binary indicator values.

**Multiclass target encoding**

| Target | Bird | Cat | Dog |
|---|---|---|---|
| Cat | 0 | 1 | 0 |
| Dog | 0 | 0 | 1 |
| Bird | 1 | 0 | 0 |

```python
from sklearn.preprocessing import LabelBinarizer

lb = LabelBinarizer()

y = ["Cat", "Dog", "Bird"]
y_encoded = lb.fit_transform(y)

print(lb.classes_)
print(lb.inverse_transform(y_encoded))
```

**When and why to use:**
- One-vs-rest classification.
- When an algorithm requires binary indicator targets.
- Multiclass ROC-AUC and ROC curve calculations where binarized targets are needed.

**When and why not to use:**
- Categorical input features (`X`) — use `OneHotEncoder`.
- Multiple labels per sample — use `MultiLabelBinarizer`.
- Standard classifiers that already accept original class labels.

**Important notes & best practices:**
- Binary classification produces one output column.
- Multiclass classification produces one column per class.
- `classes_` stores class ordering.
- Supports `inverse_transform()`.
- Use `sparse_output=True` when appropriate for large indicator matrices. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelBinarizer.html)

**Common mistake:** Assuming binary classification produces two columns.

## 7. label_binarize

Functional alternative to `LabelBinarizer` where class labels are explicitly specified.

```python
from sklearn.preprocessing import label_binarize

y_encoded = label_binarize(
    ["Cat", "Dog", "Bird"],
    classes=["Bird", "Cat", "Dog"]
)
```

**When and why to use:**
- When all possible classes are known beforehand.
- Multiclass ROC curve calculations.
- When consistent class ordering is required across datasets.

**When not to use:**
- When class labels must be discovered automatically.
- When inverse transformation is required.

**Important notes & best practices:**
- The `classes` parameter is required.
- Preserves the specified class order.
- Binary targets produce one column.
- Ensure the class order matches the model's probability output columns. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.label_binarize.html)

**Common mistake:** Using different class ordering for actual labels and predicted probabilities.

## 8. MultiLabelBinarizer

Converts targets containing multiple labels per sample into binary indicator columns.

**Movie genre classification**

| Movie genres | Action | Comedy | Drama |
|---|---:|---:|---:|
| Action, Comedy | 1 | 1 | 0 |
| Drama | 0 | 0 | 1 |
| Action, Drama | 1 | 0 | 1 |

Unlike ordinary multiclass classification, multiple columns can contain 1 in the same row.

```python
from sklearn.preprocessing import MultiLabelBinarizer

mlb = MultiLabelBinarizer()

y = [
    ["Action", "Comedy"],
    ["Drama"],
    ["Action", "Drama"]
]

y_encoded = mlb.fit_transform(y)
```

**When and why to use:**
- Movie genre classification.
- Article tagging.
- Image classification with multiple objects.
- Any classification task where a sample can belong to several classes simultaneously.

**When not to use:**
- Ordinary single-label classification.
- Regular categorical input columns.

**Important notes & best practices:**
- Input must contain collections of labels.
- Supports `inverse_transform()`.
- Use `sparse_output=True` for large label spaces.
- Unseen labels during transformation generate a warning and are ignored. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MultiLabelBinarizer.html)

**Common mistake:**

```python
# Wrong: strings are treated as character sequences
mlb.fit_transform(["Action", "Comedy"])

# Correct: each sample contains a collection of labels
mlb.fit_transform([["Action"], ["Comedy"]])
```

## 9. KBinsDiscretizer

Converts continuous numerical features into discrete intervals called bins.

**Example: Age divided into three intervals**

| Bin 0 | Bin 1 | Bin 2 |
|---|---|---|
| 20–40 | 40–60 | 60–80 |

| Original age | Encoded bin |
|---|---:|
| 25 | 0 |
| 45 | 1 |
| 65 | 2 |

```python
from sklearn.preprocessing import KBinsDiscretizer

kb = KBinsDiscretizer(
    n_bins=3,
    encode="onehot",
    strategy="quantile"
)

X_binned = kb.fit_transform(X_train)
```

**Available strategies:**

| Strategy | When to use |
|---|---|
| `uniform` | Equal-width intervals are meaningful |
| `quantile` | Approximately balanced sample counts per bin |
| `kmeans` | Data contains natural numerical clusters |

**Encoding options:**

| Encoding | Output |
|---|---|
| `ordinal` | Integer-valued bin identifiers |
| `onehot` | Sparse one-hot matrix |
| `onehot-dense` | Dense one-hot matrix |

**When and why to use:**
- Capturing step-like nonlinear relationships in linear models.
- Creating numerical categories.
- When small variations in numerical values are unimportant.
- When intervals are more meaningful than exact values.

**When and why not to use:**
- When exact numerical information is important.
- When datasets are very small.
- For decision trees and random forests, where binning is generally unnecessary because these models already create numerical splits.

**Important notes & best practices:**
- Binning causes information loss.
- Start with a small number of bins, such as 3–10, and validate performance.
- Use one-hot encoding for linear models when bins should have independent effects.
- Inspect `bin_edges_` and `n_bins_`.
- Set `random_state` for reproducibility when subsampling is used. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html)

**Common mistake:** Creating too many bins or treating arbitrary bin numbers as meaningful numerical distances.

## 10. PolynomialFeatures

Generates additional features using powers and combinations of existing features.

For two features, $x_1$ and $x_2$, with degree 2:

**Original features**

$$x_1,\quad x_2$$

↓

**Generated features (include_bias=False)**

$$x_1,\quad x_2,\quad x_1^2,\quad x_1x_2,\quad x_2^2$$

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

X_poly = poly.fit_transform(X_train)
```

**When and why to use:**
- Polynomial regression.
- When linear models underfit nonlinear relationships.
- When interactions between features influence predictions.

```text
    •                       •
      •                   •
        •               •
  - - - - - - - - - - - - - - -  Linear fit
            •       •
               • •               Polynomial fit (U-shaped)
  └─────────────────────────── Input feature
```

**When and why not to use:**
- Datasets containing hundreds or thousands of features.
- High-degree transformations on small datasets.
- Tree-based models, where interactions can often be learned directly.
- When interpretability or reliable extrapolation is important.

**Important notes & best practices:**
- Start with `degree=2`.
- Set `include_bias=False` when the model already fits an intercept.
- Use `interaction_only=True` to exclude individual feature powers.
- Apply feature scaling where appropriate.
- Prefer regularized models such as Ridge or Lasso.
- Use cross-validation to select the degree.

**Common mistake:** Using high polynomial degrees without considering feature explosion and overfitting. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)

**Polynomial feature explosion calculator**

Original features: 10 (range: 1–100)

Polynomial degree: 2 (options: 2, 3, 4, 5)

Total output features: 65

Feature expansion: 6.5x

Calculated with include_bias=False and interaction_only=False.

```python
from math import comb

features = 10  # 1–100
degree = 2     # 2, 3, 4, 5
count = comb(features + degree, degree) - 1
print("Total output features:", count)
print("Feature expansion:", count / features)
```

## 11. FunctionTransformer

Converts a custom Python function into a Scikit-Learn transformer.

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer

transformer = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1
)

X_transformed = transformer.fit_transform(X)
```

**When and why to use:**
- Logarithmic transformations.
- Square root transformations.
- Unit conversions.
- Custom mathematical operations.
- Integrating custom preprocessing into ML pipelines.

**When and why not to use:**
- When a suitable built-in transformer already exists.
- When transformations need to learn and store training statistics — create a custom estimator instead.

**Important notes & best practices:**
- `func`: Forward transformation.
- `inverse_func`: Reverse transformation.
- `kw_args`: Additional function arguments.
- `validate=True`: Enables standard input validation.
- `feature_names_out="one-to-one"`: Useful when input and output features correspond directly.
- Prefer named functions over lambda functions for reliable model serialization. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html)

**Common mistakes:**
- Applying `np.log()` to zero or negative values.
- Applying `np.log1p()` to values less than or equal to -1 when finite outputs are required.
- Calculating dataset statistics inside the transformation function, causing inconsistent preprocessing.

## 12. add_dummy_feature

Adds a constant-valued column at the beginning of the feature matrix.

```python
from sklearn.preprocessing import add_dummy_feature

X = [[2, 3], [4, 5]]

X_new = add_dummy_feature(X, value=1)

# Output:
# [[1, 2, 3],
#  [1, 4, 5]]
```

**When and why to use:**
- Implementing regression algorithms from scratch.
- Manually constructing a bias or intercept term.
- Custom mathematical calculations involving design matrices.

**When and why not to use:**
- When the model already supports `fit_intercept=True`.
- For ordinary Scikit-Learn preprocessing.
- When constant features provide no useful predictive information.

**Important notes & best practices:**
- Default constant value is `1.0`.
- Adds one extra column.
- Supports dense and sparse inputs.
- It is not a categorical encoding technique. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.add_dummy_feature.html)

**Common mistake:** Adding a dummy feature while also enabling the model's intercept, creating redundant constant terms.

---

## 13. Recommended techniques by model

| Model | Recommended techniques |
|---|---|
| Linear Regression | MaxAbsScaler, PolynomialFeatures, FunctionTransformer |
| Logistic Regression | MaxAbsScaler, KBinsDiscretizer, PolynomialFeatures |
| Ridge / Lasso | MaxAbsScaler, PolynomialFeatures |
| SVM / SVC | Feature scaling, Normalizer for suitable vector data |
| KNN | Feature scaling, Normalizer when magnitude is unimportant |
| Decision Tree | Usually no scaling required |
| Random Forest | Usually no scaling required |
| K-Means | Feature scaling, Normalizer for directional clustering |
| NLP models | Normalizer, MaxAbsScaler where appropriate |
| Multilabel classifiers | MultiLabelBinarizer for targets |

These are conditional recommendations, not mandatory preprocessing steps. For ordinary dense numerical data, `StandardScaler` is often a better starting point than `MaxAbsScaler`.

## 14. Transformer classes vs functional alternatives

| Property | Transformer class | Function |
|---|---|---|
| Examples | `MaxAbsScaler` | `maxabs_scale` |
| `fit()` | Yes | No |
| `transform()` | Yes | No |
| Stores learned parameters, when applicable | Yes | No |
| Pipeline integration | Direct | Requires wrapping |
| Production ML | Preferred | Situational |
| Quick experiments | Suitable | Preferred |

## 15. Overall best practices

The recommended approach is to use `Pipeline` and `ColumnTransformer` for consistent and reproducible preprocessing.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler
)
from sklearn.linear_model import Ridge

pipeline = Pipeline([
    ("poly", PolynomialFeatures(
        degree=2,
        include_bias=False
    )),
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
```

## 16. Common mistakes to avoid

| Mistake | Best practice |
|---|---|
| Preprocessing before train-test splitting | Split before fitting data-dependent transformations |
| Fitting preprocessing on test data | Use training-fitted transformers |
| Scaling every dataset unnecessarily | Check model and feature requirements |
| Confusing scaling with normalization | Understand column-wise vs row-wise operations |
| Using target encoders on input features | Distinguish `X` from `y` |
| Applying excessive polynomial degrees | Start with degree 2 and validate |
| Creating too many bins | Select bin counts through validation |
| Ignoring outliers | Inspect distributions before scaling |
| Adding unnecessary bias columns | Check `fit_intercept` |
| Ignoring missing values | Impute when required by the transformer or model |
| Applying all preprocessing techniques together | Select only necessary transformations |
| Preprocessing outside cross-validation | Put feature transformations inside a pipeline |

**Golden rule:** Choose preprocessing based on your data distribution, feature meaning, model requirements and cross-validation performance — not simply because a technique is available.

Official reference: [Scikit-Learn Preprocessing Documentation](https://scikit-learn.org/stable/modules/preprocessing.html)
