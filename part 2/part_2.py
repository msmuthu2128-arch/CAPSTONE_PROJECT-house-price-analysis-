import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import *

# Load data
df = pd.read_csv("cleaned_data.csv")
print(df.head())

# Features and targets
X = pd.get_dummies(
    df.drop("SalePrice", axis=1),
    drop_first=True
)

y_reg = df["SalePrice"]
y_clf = (y_reg > y_reg.median()).astype(int)

print(X.shape)


# Regression

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Linear Regression
lr = LinearRegression().fit(X_train_s, y_train)
pred = lr.predict(X_test_s)

mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("MSE:", mse)
print("R2 :", r2)

# Top 3 coefficients
top3 = (
    pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": lr.coef_
    })
    .assign(Absolute=lambda x: x.Coefficient.abs())
    .nlargest(3, "Absolute")
)

print(top3)

# Ridge
ridge = Ridge(alpha=1.0).fit(X_train_s, y_train)

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge"],
    "MSE": [
        mse,
        mean_squared_error(y_test, ridge.predict(X_test_s))
    ],
    "R2": [
        r2,
        r2_score(y_test, ridge.predict(X_test_s))
    ]
})

print(comparison)

# Classification

X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print(y_train.value_counts())

# Logistic Regression
log_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

log_model.fit(X_train_s, y_train)

pred_class = log_model.predict(X_test_s)
pred_prob = log_model.predict_proba(X_test_s)[:, 1]

print(confusion_matrix(y_test, pred_class))
print(classification_report(y_test, pred_class))

# ROC & AUC
auc = roc_auc_score(y_test, pred_prob)
fpr, tpr, _ = roc_curve(y_test, pred_prob)

plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()