# Scikit-Learn Preprocessing — When to Use What

## 1. Feature scaling techniques

Feature scaling is mainly required for algorithms that depend on **distance, gradients, variance or regularization**.

| Technique | When to use | Suitable algorithms | Reason |
|---|---|---|---|
| `StandardScaler` | Numerical features have different scales without extreme outliers | Logistic Regression, Ridge, Lasso, SVM, KNN, K-Means, PCA, Neural Networks | Makes features comparable using mean and standard deviation |
| `MinMaxScaler` | Features need a fixed range, usually 0 to 1 | Neural Networks, KNN, K-Means, SVM | Brings features into a common range |
| `RobustScaler` | Numerical data contains significant outliers | Linear Regression, Logistic Regression, SVM, KNN, K-Means | Uses median and IQR, reducing the influence of outliers |
| `MaxAbsScaler` | Sparse numerical data or data containing many zeros | Logistic Regression, Linear SVM, SGD | Preserves zeros and scales values using maximum absolute values |
| `Normalizer` | Direction or proportion matters more than magnitude | Text Classification, KNN, Document Clustering, Cosine Similarity | Scales each individual sample instead of each feature |

**Best practices:**
- Use `StandardScaler` as the default for algorithms that require scaling.
- Use `RobustScaler` when extreme outliers affect scaling.
- Use `MaxAbsScaler` for sparse data when you want to preserve sparsity.
- Use `MinMaxScaler` when a bounded training-data range is useful.

**Common mistakes:**
- Using `Normalizer` instead of `StandardScaler`.
- Using `MinMaxScaler` expecting it to handle outliers.
- Assuming `RobustScaler` removes outliers. It only reduces their influence on scaling.
- Scaling features unnecessarily for tree-based algorithms.

## 2. Categorical encoding techniques

| Technique | When to use | Suitable algorithms | Reason |
|---|---|---|---|
| `LabelEncoder` | Target variable (`y`) contains categories | Classification algorithms | Converts target labels into integers |
| `OrdinalEncoder` | Categories have a meaningful order, such as Low, Medium, High | Decision Tree, Random Forest, XGBoost, Logistic Regression | Preserves category order |
| `OneHotEncoder` | Categories have no meaningful order, such as Red, Green, Blue | Linear Regression, Logistic Regression, SVM, KNN, Neural Networks, Random Forest | Avoids creating a false order between categories |
| `TargetEncoder` | Features contain many unique categories, such as city or product ID | Linear Regression, Logistic Regression, Random Forest, XGBoost, LightGBM | Reduces the number of columns using target statistics |
| `LabelBinarizer` | Target labels need binary or one-hot representation | One-vs-Rest Classification, Neural Networks | Converts target classes into binary values |
| `MultiLabelBinarizer` | Each sample can have multiple target labels | Multi-label Classification, Neural Networks | Represents multiple labels using binary columns |

**Best practices:**
- Use `OneHotEncoder` for unordered categorical features with relatively few unique categories.
- Use `OrdinalEncoder` for ordered categories and explicitly specify their order.
- Use `TargetEncoder` for high-cardinality categorical features.
- Use `handle_unknown="ignore"` in `OneHotEncoder` to handle unseen categories.
- Use `TargetEncoder.fit_transform()` on training data to reduce target leakage through cross-fitting. <Cite refs={["turn506513search1","turn506513search3"]}/>

**Common mistakes:**
- Using `LabelEncoder` on input features (`X`) instead of target labels (`y`).
- Using `OrdinalEncoder` for unordered categories without considering false ordering.
- Using `OneHotEncoder` on thousands of unique categories without considering memory usage.
- Performing target encoding before splitting the dataset.

---

## 3. Distribution transformation techniques

| Technique | When to use | Suitable algorithms | Reason |
|---|---|---|---|
| `PowerTransformer` | Numerical data is highly skewed or has unstable variance | Linear Regression, Logistic Regression, Gaussian Naive Bayes, SVM | Reduces skewness and stabilizes variance |
| `QuantileTransformer` | Numerical data has an irregular distribution or extreme values | KNN, SVM, Logistic Regression, Neural Networks | Maps values into a uniform or normal distribution |

**Best practices:**
- Use Yeo-Johnson in `PowerTransformer` for positive, zero and negative values.
- Use Box-Cox only for strictly positive values.
- Prefer `PowerTransformer` when a smoother transformation is required.
- Consider `QuantileTransformer` when extreme values strongly affect model performance.

**Common mistakes:**
- Assuming `StandardScaler` makes data normally distributed.
- Assuming every algorithm requires normally distributed features.
- Using `QuantileTransformer` without considering distortion of original distances and linear relationships.
- Applying these transformations unnecessarily to tree-based models.

---

## 4. Binarization and discretization techniques

| Technique | When to use | Suitable algorithms | Reason |
|---|---|---|---|
| `Binarizer` | Only the presence, absence or crossing of a threshold matters | Bernoulli Naive Bayes, Logistic Regression | Converts numerical values into 0 or 1 |
| `KBinsDiscretizer` | Continuous values need to be divided into groups or intervals | Categorical Naive Bayes, Logistic Regression, Linear Regression | Allows models to capture different effects across numerical ranges |

**Best practices:**
- Use `Binarizer` when a meaningful threshold exists.
- Use `KBinsDiscretizer` with one-hot encoding when linear models need to capture different effects across intervals.
- Use ordinal bin encoding with `CategoricalNB`.

**Common mistakes:**
- Creating too many or too few intervals.
- Choosing thresholds without understanding the data.
- Losing useful numerical information through unnecessary binarization.
- Applying discretization unnecessarily to decision trees, which already learn split thresholds.

---

## 5. Feature generation and custom transformations

| Technique | When to use | Suitable algorithms | Reason |
|---|---|---|---|
| `PolynomialFeatures` | Features have nonlinear relationships or interactions | Linear Regression, Ridge, Lasso, Logistic Regression | Allows linear models to learn curved relationships and feature interactions |
| `SplineTransformer` | Numerical features have smooth, complex nonlinear relationships | Linear Regression, Ridge, Logistic Regression | Learns flexible curves across different numerical ranges |
| `FunctionTransformer` | Custom transformations are required, such as log or square root | Any suitable ML algorithm | Allows you to apply custom preprocessing logic |
| `add_dummy_feature` | A constant column is explicitly required | Custom Linear Regression implementations, custom models | Provides a constant feature for intercept calculations |
| `KernelCenterer` | A precomputed kernel matrix needs centering | Custom kernel-based algorithms, manual Kernel PCA implementations | Centers data in the kernel feature space |

**Best practices:**
- Start with `degree=2` in `PolynomialFeatures`.
- Combine polynomial features with regularization to reduce overfitting.
- Prefer `SplineTransformer` when smooth and flexible nonlinear curves are needed.
- Use `FunctionTransformer` to include custom transformations inside a pipeline.
- Use `include_bias=False` when the model already calculates an intercept.

**Common mistakes:**
- Using high polynomial degrees, causing overfitting.
- Generating too many unnecessary interaction features.
- Adding a dummy feature when `fit_intercept=True` already handles it.
- Using `KernelCenterer` on ordinary feature matrices.
- Manually centering kernels unnecessarily when Scikit-Learn's `KernelPCA` already handles centering.

---

## 6. Functional alternatives

These functions perform similar transformations to their corresponding classes.

| Function | Equivalent class | When to use |
|---|---|---|
| `scale` | `StandardScaler` | Quick standardization |
| `minmax_scale` | `MinMaxScaler` | Quick range scaling |
| `robust_scale` | `RobustScaler` | Quick outlier-resistant scaling |
| `maxabs_scale` | `MaxAbsScaler` | Quick sparse feature scaling |
| `normalize` | `Normalizer` | Quick sample normalization |
| `binarize` | `Binarizer` | Quick threshold-based conversion |
| `label_binarize` | `LabelBinarizer` | Quick target label conversion |
| `power_transform` | `PowerTransformer` | Quick skewness transformation |
| `quantile_transform` | `QuantileTransformer` | Quick distribution transformation |

**Best approach:**

| Functional approach | Class-based approach |
|---|---|
| Exploratory data analysis | Machine learning training |
| Quick experimentation | Production applications |
| One-time transformations | Reusable transformations |
| No stored fitted transformer | Stores learned transformation parameters |
| Less suitable for pipelines | Recommended for pipelines |

Prefer class-based transformers for machine learning projects to ensure consistent preprocessing of training, testing and future data.

---

## 7. Recommended preprocessing by ML algorithm

| Machine learning algorithm | Recommended techniques | Scaling requirement |
|---|---|---|
| Linear Regression | StandardScaler, OneHotEncoder, PolynomialFeatures, SplineTransformer | Optional for ordinary regression |
| Ridge Regression | StandardScaler, OneHotEncoder | Recommended |
| Lasso Regression | StandardScaler, OneHotEncoder | Recommended |
| ElasticNet | StandardScaler, OneHotEncoder | Recommended |
| Logistic Regression | StandardScaler, OneHotEncoder, TargetEncoder | Recommended |
| KNN | StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder | Highly recommended |
| SVM | StandardScaler, RobustScaler, OneHotEncoder | Highly recommended |
| Decision Tree | OrdinalEncoder, OneHotEncoder | Not required |
| Random Forest | OrdinalEncoder, OneHotEncoder, TargetEncoder | Not required |
| Extra Trees | OrdinalEncoder, OneHotEncoder | Not required |
| XGBoost | OneHotEncoder, TargetEncoder, supported native categorical encoding | Not required |
| LightGBM | TargetEncoder, supported native categorical encoding | Not required |
| CatBoost | Native categorical handling | Not required |
| Gaussian Naive Bayes | PowerTransformer, if useful | Generally not required |
| Multinomial Naive Bayes | Non-negative counts, frequencies, TF-IDF | Generally not required |
| Bernoulli Naive Bayes | Binarizer | Not required |
| Categorical Naive Bayes | OrdinalEncoder, KBinsDiscretizer | Not required |
| K-Means | StandardScaler, MinMaxScaler, RobustScaler | Highly recommended |
| DBSCAN | StandardScaler, RobustScaler | Highly recommended |
| Hierarchical Clustering | StandardScaler, RobustScaler | Highly recommended for distance-based clustering |
| PCA | StandardScaler | Recommended when feature scales differ |
| Neural Networks | StandardScaler, MinMaxScaler, OneHotEncoder | Highly recommended |
| SGD | StandardScaler, MaxAbsScaler | Highly recommended |

---

## 8. Quick technique selection cheat sheet

| Data condition or requirement | Preferred technique |
|---|---|
| Different numerical scales | `StandardScaler` |
| Fixed numerical range | `MinMaxScaler` |
| Significant outliers | `RobustScaler` |
| Sparse numerical features | `MaxAbsScaler` |
| Sample direction matters | `Normalizer` |
| Ordered categories | `OrdinalEncoder` |
| Unordered categories | `OneHotEncoder` |
| Many unique categories | `TargetEncoder` |
| Categorical target labels | `LabelEncoder`, if needed |
| Multiple labels per sample | `MultiLabelBinarizer` |
| Binary target representation | `LabelBinarizer` |
| Highly skewed data | `PowerTransformer` |
| Irregular distribution with extreme values | `QuantileTransformer` |
| Binary threshold conversion | `Binarizer` |
| Continuous values into groups | `KBinsDiscretizer` |
| Nonlinear relationships and interactions | `PolynomialFeatures` |
| Smooth nonlinear relationships | `SplineTransformer` |
| Custom transformations | `FunctionTransformer` |
| Constant feature column | `add_dummy_feature` |
| Precomputed kernel centering | `KernelCenterer` |

---

## 9. Most important best practices

- **Always split the dataset before fitting preprocessing transformers.**
- Use `fit_transform()` on training data.
- Use `transform()` on testing and future data.
- Use `Pipeline` to combine preprocessing and model training.
- Use `ColumnTransformer` to apply different transformations to numerical and categorical columns.
- Never use mean-centering on sparse data. Use `StandardScaler(with_mean=False)` if necessary.
- Never apply transformations to the target variable unless required.
- Handle missing values appropriately.
- Avoid unnecessary preprocessing for tree-based algorithms.
- Compare preprocessing techniques using cross-validation rather than assuming one technique is always better.

**Important note:** These algorithm–technique combinations are recommended starting points, not compulsory rules. The best technique depends on your dataset, model and validation performance.

**Official reference:** [Scikit-Learn Preprocessing User Guide](https://scikit-learn.org/stable/modules/preprocessing.html)
