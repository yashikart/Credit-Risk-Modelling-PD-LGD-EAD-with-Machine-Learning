# Probability of Default (PD) Modeling

This document describes the Probability of Default (PD) modeling implementation for credit risk assessment.

## Overview

The PD model predicts the likelihood that a borrower will default on their loan obligations (specifically, becoming 90+ days delinquent). This implementation includes multiple modeling approaches with comprehensive evaluation metrics.

## Models Implemented

### 1. Logistic Regression
A linear model that predicts the probability of default using a logistic function. Provides interpretable coefficients and is widely used in credit risk modeling.

### 2. Random Forest
An ensemble method that builds multiple decision trees and combines their predictions. Handles non-linear relationships and interactions well.

### 3. XGBoost
A gradient boosting framework that provides state-of-the-art performance for structured data. Often outperforms other algorithms in machine learning competitions.

### 4. Survival Analysis (Cox Model)
A time-to-event modeling approach that estimates the time until default occurs. Particularly useful for understanding the timing of defaults.

## Target Variable

**Default Definition**: Binary variable indicating if a loan becomes 90+ days delinquent (1) or not (0).

In practice, this would be derived from actual delinquency data in the loan performance files.

## Features Used

The models utilize engineered features from the feature engineering process:

- **Borrower Characteristics**: Credit score bins, DTI buckets
- **Loan Characteristics**: LTV categories, interest rate categories, loan term
- **Temporal Features**: Seasonal trends, economic conditions
- **Macroeconomic Indicators**: Unemployment rate, CPI, housing price index

## Evaluation Metrics

### 1. ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
Measures the model's ability to distinguish between defaulters and non-defaulters across all classification thresholds.

### 2. KS Statistic (Kolmogorov-Smirnov)
Measures the maximum difference between the cumulative distribution functions of defaults and non-defaults.

### 3. Gini Coefficient
Related to ROC-AUC by the formula: Gini = 2 × AUC - 1. Measures the inequality between predicted and actual outcomes.

## Implementation Details

### Data Preparation
- Loads engineered features from `credit_risk_features.parquet`
- Defines synthetic default target based on risk factors
- Handles missing values and encodes categorical variables
- Splits data into training (80%) and test (20%) sets

### Model Training
- Each model is trained on the same training dataset
- Hyperparameters use reasonable defaults
- Predictions are made on the test set for evaluation

### Model Evaluation
- All three primary metrics (ROC-AUC, KS, Gini) are calculated
- ROC curves are plotted for visual comparison
- Models are ranked by performance

## Results

The modeling process produces:
- Performance metrics for each model
- ROC curve comparison plot
- Identification of the best performing model

## Usage

Run the PD modeling script:
```bash
python pd_modeling.py
```

This will generate:
- Console output with model performance metrics
- `pd_model_roc_curves.png` - ROC curves comparison plot

## Next Steps

1. **Model Enhancement**:
   - Hyperparameter tuning using cross-validation
   - Feature selection and engineering
   - Ensemble methods combining multiple models

2. **Model Validation**:
   - Out-of-time validation
   - Population stability index (PSI) calculation
   - Champion-challenger testing

3. **Model Deployment**:
   - API development for real-time scoring
   - Batch processing pipeline
   - Model monitoring and alerting

4. **Regulatory Compliance**:
   - Documentation for model governance
   - Sensitivity analysis
   - Economic capital calculations

## Customization

To customize the PD modeling process:

1. **Adjust Target Definition**: Modify the `define_default_target()` function to use actual delinquency data
2. **Add Features**: Include additional engineered features in the `prepare_features_for_modeling()` function
3. **Modify Models**: Add new algorithms or adjust hyperparameters
4. **Enhance Evaluation**: Add additional metrics like precision, recall, or F1-score
5. **Implement Cross-Validation**: Add k-fold cross-validation for more robust performance estimates

## Dependencies

The PD modeling requires:
- scikit-learn for traditional ML algorithms
- XGBoost for gradient boosting
- lifelines for survival analysis
- matplotlib for visualization

Install with:
```bash
pip install -r requirements.txt
```