# Ames Housing Dataset - Data Cleaning and Exploratory Data Analysis

## Overview

This project uses the Ames Housing Dataset. The dataset contains information about houses and their sale prices. The goal of this project is to clean the data, identify missing values, analyze the variables, detect outliers, and create visualizations before building any machine learning model.

## Dataset Information

The dataset contains information such as:

* Sale Price
* Lot Area
* Living Area
* Number of Rooms
* Garage Information
* Neighborhood
* House Quality
* Year Built

The dataset contains both numerical and categorical variables, which makes it suitable for exploratory data analysis.


## Data Loading

The dataset was loaded using pandas.

The first five rows, data types, and dataset shape were displayed to understand the structure of the data.

Dataset Shape:

* Rows: df.shape[0]
* Columns: df.shape[1]


## Missing Value Analysis

Missing values were checked using `isnull().sum()`.

The percentage of missing values was calculated for every column.

Columns with more than 20% missing values were identified separately.

For numeric columns with less than 20% missing values, missing values were filled using the median value.

### Why Median Was Used

Median was used because it is less affected by extreme values and outliers. Some variables in the dataset are skewed, so the median gives a better representation of the center of the data than the mean.


## Duplicate Records

Duplicate rows were checked using `duplicated().sum()`.

Number of duplicate rows found:

df.duplicated().sum()

Number of rows removed:

rows_before - rows_after

After removing duplicates, the dataset was checked again for missing values.



## Data Type Conversion

The `Neighborhood` column was converted from object type to category type.

Memory usage before conversion:

memory_before

Memory usage after conversion:

memory_after

This reduced memory usage and improved efficiency.

The `Garage.Yr.Blt` column was also checked and converted to numeric format if required.



## Descriptive Statistics

Summary statistics were generated using `describe()`.

These statistics provided information about:

* Mean
* Median
* Minimum value
* Maximum value
* Standard deviation

for all numerical columns.


## Skewness Analysis

Skewness was calculated for all numerical columns.

Most skewed column:

most_skewed["Column"]

Skewness value:

most_skewed["Skewness"]

### Interpretation

A positive skew means there are a few very large values that pull the distribution to the right.

A negative skew means there are a few very small values that pull the distribution to the left.

Because skewed data contains extreme values, median imputation was preferred over mean imputation.


## Outlier Detection

The IQR method was used to identify outliers.

### SalePrice

Number of outliers:

Outlier count from IQR analysis

These outliers may represent expensive houses and were not removed.

### Lot.Area

Number of outliers:

Outlier count from IQR analysis

These outliers may represent unusually large properties and were not removed.

Outliers were kept in the dataset for future analysis.


## Visualizations

### 1. Line Plot

A line plot was created for SalePrice.

This plot shows how sale prices vary across the dataset.

### 2. Bar Chart

A bar chart was created to compare average SalePrice across different neighborhoods.

The chart shows that some neighborhoods have much higher average sale prices than others.

### 3. Histogram

A histogram was created for the most skewed variable.

The plot shows the distribution of the data and confirms the presence of skewness.

### 4. Scatter Plot

A scatter plot was created between:

* Gr.Liv.Area
* SalePrice

The plot shows a positive relationship between living area and sale price.

Houses with larger living areas generally have higher sale prices.

### 5. Box Plot

A box plot was created using:

* Neighborhood
* SalePrice

The plot shows differences in median sale prices and spread across neighborhoods.


## Correlation Analysis

A Pearson correlation matrix was calculated and displayed using a heatmap.

Highest correlation pair:

Pair printed by correlation analysis

Correlation value:

Highest correlation coefficient

### Interpretation

A strong correlation does not always mean that one variable causes the other.

Other factors such as house quality, location, or property size may influence both variables.


## Mean and Median Comparison

The two most skewed columns were selected.

For each column, both the mean and median were calculated.

The median was chosen for missing value imputation because skewed distributions can make the mean misleading.

After imputation, the dataset was checked and no missing values remained in those columns.


## Spearman Correlation Analysis

A Spearman correlation matrix was calculated and compared with the Pearson correlation matrix.

The three column pairs with the largest differences were identified.

These differences help identify relationships that are monotonic but not perfectly linear.

For feature selection in future modeling, **[ADD PEARSON OR SPEARMAN]** correlation will be used because **[ADD REASON]**.

## Grouped Aggregation

The dataset was grouped by Neighborhood and SalePrice statistics were calculated.

Highest mean group:

highest_mean

Highest standard deviation group:

highest_std

Mean ratio:

ratio

### Interpretation

A large difference between neighborhood means suggests that neighborhood is an important feature for predicting sale price.

A high standard deviation indicates that house prices within that neighborhood vary considerably.


## Cleaned Dataset

The cleaned dataset was saved as:

cleaned_data.csv

This file will be used for future modeling and analysis.
