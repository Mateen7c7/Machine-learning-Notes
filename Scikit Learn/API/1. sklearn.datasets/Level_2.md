# Dataset Generation in Scikit-Learn

Scikit-Learn provides built-in functions in the `sklearn.datasets` module to generate **synthetic (artificial) datasets** for learning, testing, and evaluating machine learning algorithms without collecting real-world data.

## 1. `make_regression()`

Generates data for regression problems where the target variable is a continuous numerical value.

### Syntax and example

```python
from sklearn.datasets import make_regression

X, y = make_regression(
    n_samples=100,
    n_features=1,
    noise=10,
    random_state=42
)

print(X.shape)  # (100, 1)
print(y.shape)  # (100,)
```

![[Pasted image 20261202123931.png]]
### Important parameters

| Parameter | Description |
|---|---|
| `n_samples` | Number of data points |
| `n_features` | Number of input features |
| `n_informative` | Number of useful features |
| `noise` | Amount of random noise |
| `bias` | Intercept of the underlying linear relationship |
| `random_state` | Reproducible results |

**Best used for:** Linear Regression, Ridge, Lasso and other regression algorithms.

**Avoid using:** To simulate complex nonlinear relationships directly.

## 2. `make_classification()`

Generates data for classification problems where the target represents discrete class labels.

### Syntax and example

```python
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=2,
    random_state=42
)
```
![[Pasted image 20261202124212.png]]
### Important parameters

| Parameter | Description |
|---|---|
| `n_samples` | Number of data points |
| `n_features` | Total input features |
| `n_informative` | Features containing useful information |
| `n_redundant` | Features derived from informative features |
| `n_classes` | Number of target classes |
| `n_clusters_per_class` | Number of clusters within each class |
| `class_sep` | Separation between classes |
| `weights` | Relative class proportions |
| `flip_y` | Fraction of randomly reassigned labels |
| `random_state` | Reproducible results |

**Best used for:** Logistic Regression, SVM, KNN, Decision Trees, Random Forest and testing imbalanced classification.

**Important note:** The sum of informative, redundant and repeated features must not exceed `n_features`.

## 3. `make_blobs()`

Generates Gaussian-shaped groups of data points around cluster centers.

### Syntax and example

```python
from sklearn.datasets import make_blobs

X, y = make_blobs(
    n_samples=300,
    n_features=2,
    centers=3,
    cluster_std=1.0,
    random_state=42
)
```
![[Pasted image 20261202124249.png]]
### Important parameters

| Parameter | Description |
|---|---|
| `n_samples` | Number of data points |
| `n_features` | Number of input features |
| `centers` | Number or coordinates of cluster centers |
| `cluster_std` | Spread of each cluster |
| `center_box` | Range for randomly generated centers |
| `random_state` | Reproducible results |

**Best used for:** K-Means, Hierarchical Clustering and Gaussian Mixture Models.

**Avoid using:** When testing complex, irregularly shaped clusters.

## 4. `make_moons()`

Generates two interleaving half-circle-shaped groups. It is useful for testing nonlinear decision boundaries.

### Syntax and example

```python
from sklearn.datasets import make_moons

X, y = make_moons(
    n_samples=200,
    noise=0.1,
    random_state=42
)
```
![[Pasted image 20261202124313.png]]
### Important parameters

| Parameter | Description |
|---|---|
| `n_samples` | Number of data points |
| `noise` | Standard deviation of Gaussian noise |
| `shuffle` | Randomly rearranges data points |
| `random_state` | Reproducible results |

**Best used for:** DBSCAN, Spectral Clustering, KNN and SVM with RBF kernel.

**Why not K-Means?** K-Means generally works better with compact, spherical clusters rather than curved clusters.

## 5. `make_circles()`

Generates two concentric circles, one inside another. The classes cannot be perfectly separated using a straight line.

### Syntax and example

```python
from sklearn.datasets import make_circles

X, y = make_circles(
    n_samples=200,
    noise=0.05,
    factor=0.5,
    random_state=42
)
```
![[Pasted image 20261202124349.png]]
### Important parameters

| Parameter | Description |
|---|---|
| `n_samples` | Number of data points |
| `noise` | Standard deviation of Gaussian noise |
| `factor` | Inner circle radius relative to outer circle |
| `shuffle` | Randomly rearranges data points |
| `random_state` | Reproducible results |

**Best used for:** DBSCAN, Spectral Clustering, Kernel SVM and nonlinear classification.

**Avoid using:** Standard Logistic Regression or Linear SVM without nonlinear feature transformation.

## Interactive parameter demonstration

Change the dataset type, noise and spread to understand how these parameters affect generated data.

Illustrative simulation of dataset shapes, not actual Scikit-Learn execution.

## How to visualize generated datasets

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

X, y = make_moons(
    n_samples=200,
    noise=0.1,
    random_state=42
)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()
```

For single-feature regression, use:

```python
plt.scatter(X[:, 0], y)
plt.show()
```

## Quick comparison

| Function | Learning task | Data shape | Target |
|---|---|---|---|
| `make_regression()` | Regression | Linear relationship | Continuous |
| `make_classification()` | Classification | Configurable groups | Discrete |
| `make_blobs()` | Clustering | Gaussian clusters | Discrete |
| `make_moons()` | Nonlinear learning | Half circles | Binary |
| `make_circles()` | Nonlinear learning | Concentric circles | Binary |

## Important notes and best practices

- **`X`** represents input features, and **`y`** represents target values or known cluster labels.
- Always set `random_state=42` (or another fixed integer) for reproducibility.
- Increase `noise` to test model robustness.
- Increase `cluster_std` to increase cluster spread.
- `make_moons()` and `make_circles()` generate exactly two features.
- For clustering, train using only `X`. Use `y` to evaluate clustering performance.
- Split generated datasets into training and testing sets when evaluating supervised models.
- Do not rely entirely on synthetic datasets to evaluate real-world model performance.
