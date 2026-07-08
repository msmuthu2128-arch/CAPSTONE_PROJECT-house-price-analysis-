### Part 2 - Machine Learning Models
### Overview

In Part 2, machine learning models are built using the cleaned dataset from Part 1.

### The goal is to:

Predict house prices using Regression
Classify houses as high-price or low-price using Classification

### Dataset
File used:

cleaned_data.csv

This dataset was created in Part 1 after cleaning and preparing the original data.

### Models Used
Regression Models
Linear Regression
Ridge Regression

These models predict the house sale price.

Classification Model
Logistic Regression

This model predicts whether a house price is:

1 = Above median price
0 = Below median price

Steps Performed
1. Load Data

The cleaned dataset is loaded into a Pandas DataFrame.

2. Prepare Features

SalePrice is used as the target column.
All other columns are used as input features.
Categorical columns are converted into numeric values using one-hot encoding.
3. Train Regression Models

The data is split into training and testing sets.

A StandardScaler is applied before training:

Linear Regression
Ridge Regression

4. Evaluate Regression Models

The following metrics are used:

Mean Squared Error (MSE)
R² Score

### The top 3 most important features are also displayed.

5. Train Classification Model

A Logistic Regression model is trained on the same dataset.

6. Evaluate Classification Model

The following results are shown:

* Confusion Matrix
* Classification Report
* ROC Curve
* AUC Score

### How to Run

Install the required packages:

* pip install pandas numpy matplotlib scikit-learn

Run the program:

* python part_2.py

### Output

The program displays:

* Regression model results
* Ridge model comparison
* Top 3 important features
* Confusion Matrix
* Classification Report
* ROC Curve
* AUC Score