# Credit Risk Modelling - Feature Engineering

This document describes the feature engineering process for credit risk modeling, including Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD) models.

## Overview

The feature engineering script creates comprehensive features from raw loan data to support credit risk modeling. It processes a sample of the data to manage memory constraints while still providing realistic features for model development.

## Feature Categories

### 1. Borrower Features

- **Credit Score Bins**: Categorical grouping of credit scores
  - Poor: 0-600
  - Fair: 601-650
  - Good: 651-700
  - Very_Good: 701-750
  - Excellent: 751-850

- **DTI Buckets**: Debt-to-Income ratio categories
  - Low: 0-20%
  - Moderate: 21-30%
  - High: 31-40%
  - Very_High: 41-100%

- **Income Categories**: Estimated income level categories
  - Low
  - Moderate
  - High
  - Very_High

### 2. Loan Features

- **LTV Categories**: Loan-to-Value ratio groupings
  - Low: 0-80%
  - Moderate: 81-90%
  - High: 91-100%
  - Very_High: >100%

- **Interest Rate Categories**: Loan interest rate groupings
  - Low: 0-3%
  - Moderate: 3.1-5%
  - High: 5.1-7%
  - Very_High: >7%

- **Loan Term Categories**: Loan duration groupings
  - Short: 0-180 months
  - Standard: 181-360 months
  - Extended: 361-480 months
  - Very_Extended: >480 months

### 3. Behavioral Features

- **Delinquency Counts**: Historical delinquency patterns
  - Delinquency_Count_Last_6M
  - Delinquency_Count_Last_12M

- **Prepayment Behavior**: Loan prepayment indicators
  - Prepayment_Flag

- **Loan Modifications**: History of loan modifications
  - Modification_Flag

- **Payment History Score**: Composite score of payment behavior

### 4. Time Features

- **Temporal Indicators**: Time-based features
  - Year
  - Quarter
  - Season (Winter, Spring, Summer, Fall)

- **Economic Conditions**: Economic cycle indicators
  - Economic_Condition (Recession/Growth)

### 5. Macroeconomic Features

- **Economic Indicators**: Broader economic context
  - Unemployment_Rate
  - CPI (Consumer Price Index)
  - Housing_Price_Index
  - Interest_Rate_Spread (loan rate minus benchmark)

## Implementation Details

The feature engineering process:

1. **Samples Data**: Loads 10,000 loan records to manage memory constraints
2. **Processes Multiple Quarters**: Combines data from 2023 Q1-Q3 and 2024 Q1-Q4
3. **Creates Categorical Features**: Uses binning techniques for numerical variables
4. **Derives Composite Features**: Combines multiple variables to create new insights
5. **Adds Contextual Features**: Incorporates temporal and economic context
6. **Saves Output**: Stores engineered features in efficient Parquet format

## Output

The process produces `credit_risk_features.parquet` containing:
- Original data columns
- 28 newly engineered feature columns
- Total of 72 columns for 9,996 loan records

## Usage

Run the feature engineering script:
```bash
python feature_engineering.py
```

The output file can be used for:
- PD model development
- LGD model development
- EAD model development
- Model validation and testing

## Customization

To customize the feature engineering process:
1. Adjust binning thresholds in the respective feature creation functions
2. Modify sample size in `load_sample_data()` function
3. Add new feature categories as needed
4. Incorporate actual macroeconomic data sources
5. Enhance behavioral features with real historical data