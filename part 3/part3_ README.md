# Part 3 – Advanced Machine Learning

## Dataset

This project uses the **cleaned_data.csv** file created in Part 1.

The target variable is:

* SalePrice (converted into a binary class using the median value)


# Task 1 – Decision Tree

A default Decision Tree model was trained.

Training Accuracy: **[ADD VALUE]**

Test Accuracy: **[ADD VALUE]**

The training accuracy is higher than the test accuracy. This shows the model may be overfitting because it learns the training data too well.

Decision Trees are called high-variance models because small changes in the data can produce a different tree.

# Task 2 – Controlled Decision Tree

A second Decision Tree was created with:

* max_depth = 5
* min_samples_split = 20

The controlled tree has a smaller gap between training and test accuracy. This reduces overfitting.

* max_depth limits the depth of the tree.
* min_samples_split prevents unnecessary splits on very small groups.


# Task 3 – Gini vs Entropy

Two Decision Trees were trained.

* Gini
* Entropy


### Formulas

Gini:
1 − Σ(pi²)

Entropy:
Σ(pi log₂(pi))

A Gini value of **0** means all samples in the node belong to the same class.


# Task 4 – Random Forest

Random Forest was trained with:

* n_estimators = 100
* max_depth = 10



Random Forest calculates feature importance by measuring how much each feature reduces Gini impurity across all trees.

Unlike Linear Regression coefficients, feature importance does not show whether the relationship is positive or negative.

Random Forest uses bagging. Each tree is trained on a different random sample of the data. This helps reduce overfitting and improves prediction.

# Task 4b – Feature Ablation

The five least important features were removed.

Full Model AUC: **[ADD VALUE]**

Reduced Model AUC: **[ADD VALUE]**

If the AUC stays almost the same, the removed features were not very useful.

If the AUC becomes lower, those features were helping the model.

A simpler model is faster and easier to maintain.


# Task 5 – Cross Validation

Five-fold cross validation was used.

Cross validation gives a better estimate of model performance because the model is tested on different data splits.


# Task 6 – GridSearchCV

A pipeline was created using:

* SimpleImputer
* StandardScaler
* RandomForestClassifier

Best Parameters:

Best ROC-AUC:

Total Model Configurations:


Grid Search checks every parameter combination and selects the best one.

Randomized Search is faster but does not test every combination.

# Task 7 – Manual Learning Curve

The training AUC becomes slightly lower as more data is used.

The test AUC improves when more training data is available.

This shows that more training data can improve model performance.


# Task 8 – Model Saving

The best model was saved as:

best_model.pkl


The model was loaded again using Joblib.

Two sample rows were used to test the loaded model.

The model made predictions successfully.

# Final Recommendation

The recommended model is **[ADD MODEL NAME]**.

This model achieved the best ROC-AUC score and performed well during cross validation.

It provides good prediction accuracy and is suitable for this dataset.