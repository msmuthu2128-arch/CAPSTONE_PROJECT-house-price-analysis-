# Task 1 - Decision Tree Baseline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
import joblib



df = pd.read_csv("cleaned_data.csv")

# Prepare Features and Target


X = pd.get_dummies(
    df.drop("SalePrice", axis=1),
    drop_first=True
)

y_clf = (df["SalePrice"] > df["SalePrice"].median()).astype(int)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_clf,
    test_size=0.2,
    random_state=42
)


# Feature Scaling

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)

X_test_s = scaler.transform(X_test)

#task 1

# Create the model
dt_model = DecisionTreeClassifier(random_state=42)

# Train the model
dt_model.fit(X_train_s, y_train)

# Predictions
train_pred = dt_model.predict(X_train_s)
test_pred = dt_model.predict(X_test_s)

# Accuracy
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)


print("Training Accuracy :", round(train_acc, 4))
print("Test Accuracy     :", round(test_acc, 4))


# Task 2 - Controlled Decision Tree

# Create the controlled decision tree
dt_control = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    random_state=42
)

# Train the model
dt_control.fit(X_train_s, y_train)

# Predictions
train_pred_control = dt_control.predict(X_train_s)
test_pred_control = dt_control.predict(X_test_s)

# Accuracy
train_acc_control = accuracy_score(y_train, train_pred_control)
test_acc_control = accuracy_score(y_test, test_pred_control)

print("\nControlled Decision Tree")
print("Training Accuracy :", round(train_acc_control, 4))
print("Test Accuracy     :", round(test_acc_control, 4))


# Comparison Table

comparison = pd.DataFrame({
    "Model": [
        "Default Decision Tree",
        "Controlled Decision Tree"
    ],
    "Training Accuracy": [
        train_acc,
        train_acc_control
    ],
    "Test Accuracy": [
        test_acc,
        test_acc_control
    ]
})

print("\nComparison of Decision Trees")
print(comparison)

# Task 3 - Gini vs Entropy Comparison
# Decision Tree using Gini
gini_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

gini_tree.fit(X_train_s, y_train)

gini_pred = gini_tree.predict(X_test_s)

gini_acc = accuracy_score(
    y_test,
    gini_pred
)

# Decision Tree using Entropy
entropy_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    random_state=42
)

entropy_tree.fit(X_train_s, y_train)

entropy_pred = entropy_tree.predict(X_test_s)

entropy_acc = accuracy_score(
    y_test,
    entropy_pred
)

# Display Results
comparison = pd.DataFrame({
    "Criterion": [
        "Gini",
        "Entropy"
    ],
    "Test Accuracy": [
        gini_acc,
        entropy_acc
    ]
})

print("\nGini vs Entropy")
print(comparison)

# Task 4 - Random Forest



# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# Train model
rf_model.fit(X_train_s, y_train)

# Predictions
train_pred = rf_model.predict(X_train_s)
test_pred = rf_model.predict(X_test_s)

# Probability predictions
test_prob = rf_model.predict_proba(X_test_s)[:, 1]

# Accuracy
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)

# ROC AUC
auc = roc_auc_score(y_test, test_prob)

print("Random Forest Results")
print("Training Accuracy :", round(train_acc,4))
print("Test Accuracy     :", round(test_acc,4))
print("ROC AUC           :", round(auc,4))

# Top 5 Important Features

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

top5 = importance.head(5)

print("\nTop 5 Important Features")
print(top5)


# Task 4a - Gradient Boosting



# Create model
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Train model
gb_model.fit(X_train_s, y_train)

# Predictions
gb_train_pred = gb_model.predict(X_train_s)
gb_test_pred = gb_model.predict(X_test_s)

# Probability predictions
gb_prob = gb_model.predict_proba(X_test_s)[:, 1]

# Accuracy
gb_train_acc = accuracy_score(y_train, gb_train_pred)
gb_test_acc = accuracy_score(y_test, gb_test_pred)

# ROC-AUC
gb_auc = roc_auc_score(y_test, gb_prob)

print("Training Accuracy :", round(gb_train_acc, 4))
print("Test Accuracy     :", round(gb_test_acc, 4))
print("ROC AUC           :", round(gb_auc, 4))


# Task 4b - Feature Ablation Study

# Find the 5 least important features
lowest_features = importance.tail(5)

print("5 Least Important Features")
print(lowest_features)

# Feature names
remove_features = lowest_features["Feature"].tolist()

# Remove features
X_reduced = X.drop(columns=remove_features)

# Split data again
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reduced,
    y_clf,
    test_size=0.2,
    random_state=42
)

# Scale data
scaler = StandardScaler()

X_train_r = scaler.fit_transform(X_train_r)
X_test_r = scaler.transform(X_test_r)

# Train Random Forest
rf_reduced = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

rf_reduced.fit(X_train_r, y_train_r)

# Predict probabilities
reduced_prob = rf_reduced.predict_proba(X_test_r)[:, 1]

# Calculate AUC
reduced_auc = roc_auc_score(y_test_r, reduced_prob)


print("Full Model AUC    :", round(auc, 4))
print("Reduced Model AUC :", round(reduced_auc, 4))


# Task 5 - Cross Validated Comparison

# 5-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Models
log_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

tree_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    random_state=42
)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Cross Validation Scores

log_auc = cross_val_score(
    log_model,
    X_train_s,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

tree_auc = cross_val_score(
    tree_model,
    X_train_s,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

rf_auc = cross_val_score(
    rf_model,
    X_train_s,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

gb_auc = cross_val_score(
    gb_model,
    X_train_s,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

# Comparison Table

cv_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Mean AUC": [
        log_auc.mean(),
        tree_auc.mean(),
        rf_auc.mean(),
        gb_auc.mean()
    ],
    "Std AUC": [
        log_auc.std(),
        tree_auc.std(),
        rf_auc.std(),
        gb_auc.std()
    ]
})

print("\nCross Validation Results")
print(cv_results)


# Task 6 - Pipeline and GridSearchCV

# Create Pipeline
pipeline = make_pipeline(

    SimpleImputer(strategy="median"),

    StandardScaler(),

    RandomForestClassifier(random_state=42)

)

# Parameter Grid
param_grid = {

    "randomforestclassifier__n_estimators": [50, 100, 200],

    "randomforestclassifier__max_depth": [5, 10, None],

    "randomforestclassifier__min_samples_leaf": [1, 5]

}

# Cross Validation

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)

# Grid Search
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)

# Train the Grid Search
grid.fit(X_train, y_train)

# Best Pipeline
best_pipeline = grid.best_estimator_

print("Best Parameters")
print(grid.best_params_)

print("\nBest ROC AUC")
print(round(grid.best_score_, 4))

# Total Model Configurations

total_models = 3 * 3 * 2 * 5

print("Total Models Evaluated :", total_models)


# Task 7 - Manual Learning Curve

fractions = [0.2, 0.4, 0.6, 0.8, 1.0]

results = []

for f in fractions:

    size = int(f * len(X_train))

    X_small = X_train.iloc[:size]
    y_small = y_train.iloc[:size]

    # Train best pipeline
    best_pipeline.fit(X_small, y_small)

    # Training probabilities
    train_prob = best_pipeline.predict_proba(X_small)[:, 1]

    # Test probabilities
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]

    # Calculate AUC
    train_auc = roc_auc_score(y_small, train_prob)

    test_auc = roc_auc_score(y_test, test_prob)

    results.append([
        f,
        train_auc,
        test_auc
    ])

learning_curve = pd.DataFrame(
    results,
    columns=[
        "Training Fraction",
        "Training AUC",
        "Test AUC"
    ]
)

print("\nManual Learning Curve")
print(learning_curve)

# Task 8 - Save Best Model

joblib.dump(best_pipeline, "best_model.pkl")


# Load Saved Model

loaded_model = joblib.load("best_model.pkl")


# Use two rows from the test data

sample_data = X_test.iloc[:2]

prediction = loaded_model.predict(sample_data)

print("Predictions:", prediction)