# sklearn.datasets — Beginner to Advanced Learning Roadmap

The following learning order is based on practical importance, complexity, and common machine learning use cases.

## Level 1 — Beginner: Built-in datasets

Learn how to load datasets, understand features, targets, and dataset structures.

| Order | Function | Purpose |
|---:|---|---|
| 1 | `load_iris()` | Multiclass classification |
| 2 | `load_breast_cancer()` | Binary classification |
| 3 | `load_wine()` | Multiclass classification |
| 4 | `load_diabetes()` | Regression |
| 5 | `load_digits()` | Image classification |
| 6 | `load_linnerud()` | Multi-output regression |

## Level 2 — Beginner: Synthetic datasets

See this below file for more info / practical
[[Level_2]]
Learn how to generate artificial datasets for training and testing ML algorithms.

| Order | Function                | Purpose                                 |
| ----: | ----------------------- | --------------------------------------- |
|     7 | `make_regression()`     | Generate regression data                |
|     8 | `make_classification()` | Generate classification data            |
|     9 | `make_blobs()`          | Generate clusters                       |
|    10 | `make_moons()`          | Nonlinear classification and clustering |
|    11 | `make_circles()`        | Nonlinear classification and clustering |

## Level 3 — Intermediate: Real-world datasets

Learn how to download and work with external datasets.

| Order | Function | Purpose |
|---:|---|---|
| 12 | `fetch_california_housing()` | Housing price regression |
| 13 | `fetch_openml()` | Access external ML datasets |
| 14 | `fetch_covtype()` | Forest cover classification |
| 15 | `fetch_20newsgroups()` | Text classification |
| 16 | `fetch_20newsgroups_vectorized()` | Pre-vectorized text data |
| 17 | `fetch_rcv1()` | Multilabel text classification |
| 18 | `fetch_kddcup99()` | Network intrusion detection |

## Level 4 — Intermediate: File and dataset management

Learn how to load, save, download, and manage datasets.

| Order | Function | Purpose |
|---:|---|---|
| 19 | `get_data_home()` | Locate dataset storage |
| 20 | `clear_data_home()` | Clear cached datasets |
| 21 | `fetch_file()` | Download external files |
| 22 | `load_files()` | Load text files from directories |
| 23 | `load_svmlight_file()` | Load sparse dataset files |
| 24 | `load_svmlight_files()` | Load multiple sparse dataset files |
| 25 | `dump_svmlight_file()` | Save data in SVMlight format |

## Level 5 — Intermediate: Image datasets

Learn how to work with images and facial recognition datasets.

| Order | Function | Purpose |
|---:|---|---|
| 26 | `load_sample_image()` | Load a single sample image |
| 27 | `load_sample_images()` | Load sample images |
| 28 | `fetch_olivetti_faces()` | Facial image datasets |
| 29 | `fetch_lfw_people()` | Face recognition |
| 30 | `fetch_lfw_pairs()` | Face verification |

## Level 6 — Advanced: Specialized synthetic datasets

Learn complex dataset generation for advanced classification, regression, and dimensionality reduction.

| Order | Function | Purpose |
|---:|---|---|
| 31 | `make_multilabel_classification()` | Multilabel classification |
| 32 | `make_gaussian_quantiles()` | Gaussian-based classification |
| 33 | `make_hastie_10_2()` | Binary classification benchmarking |
| 34 | `make_friedman1()` | Nonlinear regression |
| 35 | `make_friedman2()` | Nonlinear regression |
| 36 | `make_friedman3()` | Nonlinear regression |
| 37 | `make_sparse_uncorrelated()` | Sparse regression |
| 38 | `make_s_curve()` | Manifold learning |
| 39 | `make_swiss_roll()` | Manifold learning |
| 40 | `fetch_species_distributions()` | Geographical species distribution modeling |

## Level 7 — Advanced: Matrix generation and biclustering

Learn specialized mathematical datasets used in advanced ML and statistical modeling.

| Order | Function | Purpose |
|---:|---|---|
| 41 | `make_low_rank_matrix()` | Low-rank matrix generation |
| 42 | `make_spd_matrix()` | Symmetric positive-definite matrices |
| 43 | `make_sparse_spd_matrix()` | Sparse positive-definite matrices |
| 44 | `make_sparse_coded_signal()` | Sparse coding and dictionary learning |
| 45 | `make_biclusters()` | Biclustering datasets |
| 46 | `make_checkerboard()` | Checkerboard biclustering datasets |

## Learning progress tracker

**0% — 0 of 46 functions completed**

- [ ] Level 1 — Built-in datasets (6 functions)
- [ ] Level 2 — Synthetic datasets (5 functions)
- [ ] Level 3 — Real-world datasets (7 functions)
- [ ] Level 4 — Dataset management (7 functions)
- [ ] Level 5 — Image datasets (5 functions)
- [ ] Level 6 — Specialized datasets (10 functions)
- [ ] Level 7 — Matrix generation (6 functions)

Reset progress: Uncheck all levels.

## Best approach

For every function, learn the following:

- Purpose and use cases.
- Important parameters.
- Return values and data types.
- Practical code examples.
- Dataset shape and visualization.
- Common mistakes and best practices.

**Recommendation:** Complete Levels 1–3 first, then continue learning other Scikit-Learn modules. Learn Levels 4–7 when required for specific projects.

**Important note:** Your original list contains 46 functions, not 47. All 46 are included in this roadmap. The learning order is a recommended practical sequence, not an official Scikit-Learn curriculum.
