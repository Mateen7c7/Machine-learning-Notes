# Scikit-Learn Preprocessing — When to Use What

## 1. Feature scaling techniques

Feature scaling is mainly required for algorithms that depend on **distance, gradients or feature magnitudes**.

| Technique | When to use | Suitable ML algorithms | Reason |
|---|---|---|---|
| `StandardScaler` | Numerical features with different scales | Logistic Regression, SVM, KNN, K-Means, PCA, Ridge, Lasso | Brings features to a comparable scale |
| `scale` | Quick standardization for data exploration | Same as StandardScaler | Functional alternative |
| `MinMaxScaler` | When values need to be within a fixed range, usually 0–1 | Neural Networks, KNN, K-Means | Maintains relative differences within a fixed training-data range |
| `minmax_scale` | Quick Min-Max scaling for exploration | Same as MinMaxScaler | Functional alternative |
| `RobustScaler` | Numerical data containing significant outliers | SVM, KNN, Logistic Regression, K-Means | Uses median and interquartile range, reducing the influence of outliers |
| `robust_scale` | Quick robust scaling for exploration | Same as RobustScaler | Functional alternative |

### Which scaler should you choose?

```mermaid
flowchart TD
 A[Numerical features] --> B{Significant outliers?}
 B -->|Yes| C[RobustScaler]
 B -->|No| D{Need a fixed range?}
 D -->|Yes| E[MinMaxScaler]
 D -->|No| F[StandardScaler]
```

### Scaling behaviour

```text
StandardScaler
Axis: -3, 0, 3
Points: -1.12, -0.98, -0.71, -0.03, 1.46, 1.38
Mean = 0, standard deviation = 1 (nonconstant features)

MinMaxScaler
Axis: 0, 0.5, 1
Points: 0, 0.05, 0.15, 0.42, 0.78, 1
Training values scaled between 0 and 1

RobustScaler
Axis: -3, 0, 3
Points: -1.2, -1, -0.6, 0, 1, 2.1
Median centered at 0; scaled using IQR
```

Illustrative distributions, not transformations of the same dataset.

**Important notes:**

- `StandardScaler` does not make data normally distributed.
- `MinMaxScaler` is sensitive to outliers. New data can fall outside the training range.
- `RobustScaler` reduces the influence of outliers but does not remove them.
- Prefer scaler classes over functional alternatives for actual ML projects.

## 2. Categorical encoding techniques

| Technique | When to use | Suitable ML algorithms | Reason |
|---|---|---|---|
| `LabelEncoder` | Encoding target variable (`y`) | Classification algorithms | Converts class labels into integers |
| `OrdinalEncoder` | Categories having a meaningful order | Decision Tree, Random Forest, Gradient Boosting; other models when numeric ordering is appropriate | Preserves category order |
| `OneHotEncoder` | Categories having no meaningful order | Logistic Regression, SVM, KNN, Random Forest, Neural Networks | Avoids creating a false numerical order |

### Which encoder should you choose?

```mermaid
flowchart TD
 A[Categorical data] -->|Target y| B[LabelEncoder]
 B --- C[Spam, Not Spam]
 A -->|Features X| D{Meaningful order?}
 D -->|Yes| E[OrdinalEncoder]
 E --- F[Low, Medium, High]
 D -->|No| G[OneHotEncoder]
 G --- H[Red, Blue, Green]
```

**Important notes and best practices:**

- Use `LabelEncoder` only for target labels, not input features. Many classifiers accept string labels directly.
- Explicitly specify the category order in `OrdinalEncoder`.
- Use `OneHotEncoder(handle_unknown='ignore')` to handle unseen categories.
- Avoid One-Hot Encoding for features containing thousands of unique categories without considering dimensionality and memory usage.
- Ordinal encoding can introduce artificial distances between categories.

## 3. Binarization techniques

| Technique | When to use | Suitable ML algorithms | Reason |
|---|---|---|---|
| `Binarizer` | When only presence, absence or a threshold matters | Bernoulli Naive Bayes, Logistic Regression, Decision Tree | Converts numerical values into 0 or 1 |
| `binarize` | Quick threshold-based conversion | Same as Binarizer | Functional alternative |

**Example:** Threshold = 50

| Original value | Binarized value |
|---:|---:|
| 20 | 0 |
| 45 | 0 |
| 50 | 0 |
| 75 | 1 |
| 90 | 1 |

**Important notes:**

- Values greater than the threshold become 1; others become 0.
- Use it only when the exact numerical value is not important.
- Avoid unnecessary binarization because it causes information loss.

## 4. Which ML algorithms need scaling?

| ML algorithm | Scaling needed? | Recommended scaler |
|---|---|---|
| Linear Regression | Optional | StandardScaler |
| Logistic Regression | Recommended | StandardScaler |
| Ridge, Lasso, ElasticNet | Strongly recommended | StandardScaler |
| KNN | Strongly recommended | StandardScaler / RobustScaler |
| K-Means | Strongly recommended | StandardScaler / RobustScaler |
| SVM | Strongly recommended | StandardScaler |
| PCA | Usually recommended | StandardScaler |
| DBSCAN | Strongly recommended | StandardScaler / RobustScaler |
| Neural Networks | Strongly recommended | StandardScaler / MinMaxScaler |
| Decision Tree | Not required | None |
| Random Forest | Not required | None |
| XGBoost | Not required for tree models | None |
| LightGBM | Not required | None |
| Gaussian Naive Bayes | Generally not required | None |
| Multinomial Naive Bayes | Generally not required | Preserve non-negative features |
| Bernoulli Naive Bayes | Binary features preferred | Binarizer if needed |

These are general recommendations, not mandatory rules. The final choice depends on your dataset.

## 5. Common mistakes to avoid

| Common mistake | Correct approach |
|---|---|
| Scaling before train-test splitting | Split first, then fit the scaler |
| Fitting the scaler on test data | Use only `transform()` on test data |
| Using `LabelEncoder` on input features | Use OrdinalEncoder or OneHotEncoder |
| Using MinMaxScaler with extreme outliers | Consider RobustScaler |
| Scaling tree-based models unnecessarily | Keep original numerical values |
| Using StandardScaler with MultinomialNB | Preserve non-negative values |
| Ignoring unseen categories | Configure `handle_unknown` |
| Scaling all columns blindly | Preprocess numerical and categorical columns separately |
| Preprocessing before cross-validation | Put preprocessing inside a Pipeline |

## 6. Best approach for real-world ML projects

- **StandardScaler:** Default choice for scale-sensitive algorithms.
- **RobustScaler:** When significant outliers are present.
- **MinMaxScaler:** When a bounded training-data range is useful.
- **LabelEncoder:** Target labels only, when encoding is needed.
- **OrdinalEncoder:** Ordered categorical features.
- **OneHotEncoder:** Unordered categorical features.
- **Binarizer:** Threshold-based binary features.

**Best practice:** Use `ColumnTransformer` to apply different preprocessing techniques to different columns and `Pipeline` to combine preprocessing with model training. This helps prevent data leakage and ensures consistent preprocessing during training, validation and prediction.
