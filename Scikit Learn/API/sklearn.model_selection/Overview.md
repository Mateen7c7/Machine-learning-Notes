In Scikit-learn, `sklearn.model_selection` provides tools for splitting data, selecting the best model settings, tuning models and evaluating their performance.

## 1. Splitters

- **What:** Divide a dataset into training, validation and testing sets.
- **When:** Before training or during cross-validation.
- **Why:** To evaluate how well a model performs on unseen data.
- **Examples:** `train_test_split`, `KFold`, `StratifiedKFold`, `TimeSeriesSplit`.

## 2. Hyper-parameter optimizers

- **What:** Search for the best combination of model hyperparameters.
- **When:** When you want to improve a model's performance by finding better settings.
- **Why:** To avoid manually testing different combinations of hyperparameters.
- **Examples:** `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`.

## 3. Post-fit model tuning

- **What:** Adjust how an already trained model makes final predictions without changing its underlying learned parameters.
- **When:** After training, especially in binary classification problems.
- **Why:** To improve specific metrics such as precision, recall or F1-score by adjusting the decision threshold.
- **Examples:** `TunedThresholdClassifierCV`, `FixedThresholdClassifier`.

## 4. Model validation

- **What:** Evaluate how well a model learns and generalizes to unseen data.
- **When:** During and after model development.
- **Why:** To measure performance, compare models and identify overfitting or underfitting.
- **Examples:** `cross_val_score`, `cross_validate`, `learning_curve`, `validation_curve`.

## 5. Visualization

- **What:** Visually display model performance and validation results using graphs.
- **When:** When analysing model behaviour or diagnosing performance problems.
- **Why:** To make results easier to understand and identify problems.
- **Examples:** `LearningCurveDisplay`, `ValidationCurveDisplay`.

## Quick summary

| Category | Main purpose |
|---|---|
| Splitters | Divide the data |
| Hyper-parameter optimizers | Find the best model settings |
| Post-fit model tuning | Adjust the model's decision-making |
| Model validation | Evaluate model performance |
| Visualization | Understand model behaviour visually |

**Typical ML workflow**

```text
Data splitting
       ↓
Model training & validation
       ↓
Hyperparameter optimization
       ↓
Post-fit tuning (if needed)
       ↓
Final model evaluation
       ↓
Visualization
```

**Important best practices:**
- Never use test data for hyperparameter or threshold tuning.
- Use cross-validation for more reliable performance evaluation.
- Visualization can be used throughout the workflow, not just at the end.
- Post-fit tuning is optional, not mandatory.
