These are **functions**, not modules, available inside the `sklearn.datasets` module.

- **Library:** `scikit-learn`
- **Package:** `sklearn`
- **Module:** `sklearn.datasets`
- **Functions:** `load_iris()`, `make_regression()`, `fetch_openml()`, etc.

## Categories of `sklearn.datasets`

The 47 functions you listed can be organized into five categories.

| Category | Purpose | Count |
|---|---|---:|
| `load_*` | Load built-in datasets or local files | 12 |
| `fetch_*` | Download or retrieve external datasets and files | 12 |
| `make_*` | Generate synthetic datasets and matrices | 20 |
| `*_data_home` | Manage dataset storage | 2 |
| `dump_*` | Save datasets to files | 1 |

## Examples

**1. Load a built-in dataset**

```python
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
```

**2. Fetch a real-world dataset**

```python
from sklearn.datasets import fetch_california_housing

X, y = fetch_california_housing(return_X_y=True)
```

**3. Generate a synthetic dataset**

```python
from sklearn.datasets import make_regression

X, y = make_regression(
    n_samples=100,
    n_features=5,
    random_state=42
)
```

## Recommended learning order

| Priority | Functions |
|---|---|
| High | `load_iris`, `load_digits`, `load_wine`, `load_diabetes`, `load_breast_cancer` |
| High | `make_classification`, `make_regression`, `make_blobs` |
| High | `fetch_california_housing`, `fetch_openml` |
| Medium | `make_moons`, `make_circles`, `make_multilabel_classification` |
| Medium | `load_files`, `fetch_20newsgroups` |
| Low | Remaining specialized functions |

**Important best practices:**
- Use `load_*` for learning and quick experiments.
- Use `fetch_*` for larger, real-world datasets.
- Use `make_*` for controlled experiments and algorithm testing.
- Set `random_state=42` in supported dataset generators for reproducibility.
- Do not rely solely on synthetic datasets to evaluate real-world model performance.
