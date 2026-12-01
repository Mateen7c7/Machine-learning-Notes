# Machine Learning Fundamentals in Scikit-Learn

## 1. Features (`X`) and Target (`y`)

- **Features (`X`):** Input variables that the model uses to learn and make predictions.
- **Target (`y`):** The output variable that the model needs to predict.

### Example: House price prediction

| Area (sq.ft) | Bedrooms | Age | Price (₹ lakh) |
|---:|---:|---:|---:|
| 1000 | 2 | 5 | 30 |
| 1500 | 3 | 3 | 45 |
| 2000 | 4 | 2 | 60 |

```python
import pandas as pd

df = pd.DataFrame({
    "Area": [1000, 1500, 2000],
    "Bedrooms": [2, 3, 4],
    "Age": [5, 3, 2],
    "Price": [30, 45, 60]
})

X = df.drop(columns=["Price"])
y = df["Price"]
```

| Property | X | y |
|---|---|---|
| Purpose | Input | Output |
| Dimension | Usually 2D | Usually 1D |
| Shape | (3, 3) | (3,) |
| Also called | Independent variables | Dependent variable |

**Best practice:** Never include the target column in `X`. It causes data leakage.

---

## 2. Supervised and Unsupervised Learning

```text
Machine Learning
├── Supervised Learning (X and y)
│   ├── Classification
│   └── Regression
└── Unsupervised Learning (X only)
    ├── Clustering
    └── Dimensionality Reduction
```

### A. Supervised Learning

The model learns from input features (`X`) and known answers (`y`). After training, it predicts answers for new data.

**Examples:** House price prediction, spam detection, disease prediction.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X, y)

# Predict house price using matching feature names
model.predict(pd.DataFrame({
    "Area": [1800], "Bedrooms": [3], "Age": [2]
}))
```

**Syntax:**

```python
model.fit(X, y)
model.predict(X_new)
```

### B. Unsupervised Learning

The model learns from input features (`X`) without a target (`y`). It discovers hidden patterns, groups or structures in data.

**Example:** Grouping customers based on their spending.

```python
from sklearn.cluster import KMeans

X = [[20, 1000], [22, 1200],
     [45, 8000], [48, 9000]]

model = KMeans(n_clusters=2, random_state=42)
model.fit(X)

print(model.labels_)
```

The model divides customers into two groups based on their features. In practice, consider scaling features before KMeans because it uses distances.

### Supervised vs Unsupervised

| Property | Supervised | Unsupervised |
|---|---|---|
| Input | X and y | X only |
| Data | Labelled | Unlabelled |
| Goal | Predict outcomes | Discover patterns |
| Tasks | Classification, regression | Clustering, dimensionality reduction |
| Algorithms | Linear Regression, Random Forest | KMeans, DBSCAN, PCA |

---

## 3. Classification and Regression

Both are common types of **supervised learning**.

### A. Classification

Classification predicts a **category or class label**.

Examples:

- Email → Spam or Not Spam
- Loan → Approved or Rejected
- Fruit → Apple, Orange or Banana

A classifier can learn a decision boundary that separates classes.

```python
from sklearn.linear_model import LogisticRegression

# Hours studied
X = [[1], [2], [3], [5], [6], [8]]

# 0 = Fail, 1 = Pass
y = [0, 0, 0, 1, 1, 1]

model = LogisticRegression()
model.fit(X, y)

print(model.predict([[7]]))
```

**Output:**

```python
[1]  # Pass
```

**Common classification algorithms:**

- LogisticRegression
- DecisionTreeClassifier
- RandomForestClassifier
- KNeighborsClassifier
- SVC

### B. Regression

Regression predicts a **numerical value**, typically continuous.

Examples: House price, salary, temperature and sales prediction.

The regression model learns the relationship between features and the numerical target. In linear regression, it finds a best-fit line by minimizing squared residuals.

```python
from sklearn.linear_model import LinearRegression

# Years of experience
X = [[1], [2], [3], [4], [5]]

# Salary in lakhs
y = [3, 4, 5, 6, 7]

model = LinearRegression()
model.fit(X, y)

print(model.predict([[6]]))
```

**Output:**

```python
[8.]  # 8 lakh salary
```

**Common regression algorithms:**

- LinearRegression
- Ridge
- Lasso
- DecisionTreeRegressor
- RandomForestRegressor
- SVR

### Classification vs Regression

| Property | Classification | Regression |
|---|---|---|
| Target | Categorical | Numerical |
| Prediction | Class label | Numerical value |
| Example | Pass or Fail | Exam score |
| Algorithms | LogisticRegression | LinearRegression |
| Evaluation metrics | Accuracy, Precision, Recall, F1 | MAE, MSE, RMSE, R² |

---

## 4. How to choose the correct learning type?

```text
Do you have a target (y)?
├── Yes → Supervised Learning
│   ├── Categorical target → Classification
│   └── Numerical quantity → Regression
└── No → Unsupervised Learning (to discover patterns)
```

---

## 5. Common mistakes and best practices

| Common mistake | Best practice |
|---|---|
| Including `y` inside `X` | Separate features and target |
| Passing 1D features | Keep `X` two-dimensional |
| Evaluating on training data | Use `train_test_split()` |
| Using accuracy for regression | Use MAE, RMSE or R² |
| Using regression for class labels | Use classification algorithms |
| Assuming all numerical targets require regression | Check what the numbers represent |
| Scaling before splitting data | Fit preprocessing on training data only |

### Important notes 

- `LogisticRegression` is a classification algorithm despite its name.
- Numerical labels such as `0`, `1`, and `2` can represent categories.
- `fit()` trains the model.
- `predict()` generates predictions for supported estimators.
- `transform()` transforms data for supported estimators.
- These examples use small datasets for learning purposes. Real-world models require proper preprocessing, training, testing and evaluation.
