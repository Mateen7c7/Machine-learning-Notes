
## **Estimators**

An estimator is an object that **learns information from data** using the `fit()` method.

 ## **Example: StandardScaler** 

``` python
from sklearn.preprocessing import StandardScaler

X = [[10], [20], [30]]

scaler = StandardScaler()
scaler.fit(X)

print(scaler.mean_)
print(scaler.var_)

# Output

[20.]
[66.66666667]
```

Here, the estimator learns the mean and variance from the data.

**Common estimators:** `StandardScaler`, `LinearRegression`, `DecisionTreeClassifier`, `KMeans`





## **Transformers**

A transformer is an object that **changes data into a different representation** using the  `transform()` method.

Transformers in Scikit-Learn are also estimators.

**Example: StandardScaler**

``` python
from sklearn.preprocessing import StandardScaler

X = [[10], [20], [30]]

scaler = StandardScaler()

scaler.fit(X)
X_scaled = scaler.transform(X)

print(X_scaled)
```

Out put
```
[[-1.22474487]
 [ 0.        ]
 [ 1.22474487]]
```

## **Predictors**

A predictor is an object that **makes predictions using learned information** through the `predict()` method.

Predictors in Scikit-Learn are also estimators.

**Example: LinearRegression**

``` python
from sklearn.linear_model import LinearRegression

X = [[1], [2], [3]]
y = [10, 20, 30]

model = LinearRegression()

model.fit(X, y)
prediction = model.predict([[4]])

print(prediction)
# Output
[40.]
```

