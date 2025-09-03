# Credit Risk Modelling Project Summary
PD, LGD & EAD with Machine Learning

## Project Overview

This project implements a comprehensive credit risk modeling framework with three key components:
1. **Probability of Default (PD)** - Likelihood of borrower default
2. **Loss Given Default (LGD)** - Loss severity if default occurs
3. **Exposure at Default (EAD)** - Exposure amount at time of default

## Completed Components

### 1. Data Preprocessing
**File**: `full_data_preprocessing.py`

Key features implemented:
- Merges 2023 Q1-Q4 + 2024 Q1-Q4 datasets into a consolidated dataset
- Processes only essential columns:
  - Loan ID
  - Origination Date
  - Balance
  - Interest Rate
  - Credit Score
  - LTV
  - DTI
  - Delinquency Status
  - Property Type
- Handles missing values using mean imputation
- Manages outliers with reasonable value capping
- Encodes categorical variables
- Uses Dask for memory-efficient processing of large datasets
- Stores output in Parquet format for faster loading
- Supports optional sampling of 10,000 loans for modeling

### 2. Feature Engineering
**File**: `feature_engineering.py`

Created comprehensive features across five categories:

#### Borrower Features
- Credit score bins (Poor, Fair, Good, Very_Good, Excellent)
- DTI buckets (Low, Moderate, High, Very_High)
- Income categories (Low, Moderate, High, Very_High)

#### Loan Features
- LTV categories (Low, Moderate, High, Very_High)
- Interest rate categories (Low, Moderate, High, Very_High)
- Loan term categories (Short, Standard, Extended, Very_Extended)

#### Behavioral Features
- Rolling delinquency counts (6M, 12M)
- Prepayment flags
- Modification flags
- Payment history scores

#### Time Features
- Quarter and year indicators
- Seasonal trends (Winter, Spring, Summer, Fall)
- Economic conditions (Recession/Growth)

#### Macroeconomic Features
- Unemployment rate
- Consumer Price Index (CPI)
- Housing price index
- Interest rate spread

### 3. Output Files
- `processed_credit_risk_data.parquet` - Preprocessed data (directory created)
- `credit_risk_features.parquet` - Engineered features (407KB, 9,996 loans, 72 features)

## Next Steps for Model Development

### PD Model Development
1. Define default events (90+ days delinquent, foreclosure, charged-off)
2. Develop multiple model approaches:
   - Logistic Regression
   - Gradient Boosting (XGBoost, LightGBM)
   - Survival Analysis
3. Validate using AUC, KS statistic, Gini, calibration plots

### LGD Model Development
1. Calculate LGD = 1 - (Recovery / UPB at Default)
2. Implement regression approaches:
   - Ordinary Least Squares (OLS)
   - Beta regression
   - Random Forest
3. Validate with RMSE, MAE, R²

### EAD Model Development
1. Extract current balance and utilization metrics
2. Calculate Credit Conversion Factor (CCF)
3. Build predictive models using regression and ML

### Model Validation & Monitoring
1. Backtest predictions vs actuals
2. Perform stability checks (PSI, drift detection)
3. Create monitoring reports

## Technical Implementation

### Environment Setup
- Python 3.8+
- Key packages: pandas, dask, numpy, scikit-learn
- Requirements in `requirements.txt`

### Data Handling
- Memory-efficient processing with Dask
- Parquet format for fast I/O
- Sampling capabilities for development

### Code Structure
- Modular design for maintainability
- Comprehensive error handling
- Detailed logging and progress tracking

## How to Use

1. **Preprocessing**:
   ```bash
   python full_data_preprocessing.py
   ```

2. **Feature Engineering**:
   ```bash
   python feature_engineering.py
   ```

3. **Examine Features**:
   ```bash
   python examine_features.py
   ```

## Project Documentation

- `README.md` - Data preprocessing documentation
- `FEATURES_README.md` - Feature engineering documentation
- `PROJECT_SUMMARY.md` - This document

## Future Enhancements

1. **Advanced Modeling**:
   - Deep learning models for complex patterns
   - Ensemble methods for improved accuracy
   - Bayesian approaches for uncertainty quantification

2. **Real-time Features**:
   - Integration with live data sources
   - Streaming feature computation
   - Real-time model scoring

3. **Model Governance**:
   - Automated model retraining
   - A/B testing framework
   - Regulatory reporting automation

4. **Expanded Data Sources**:
   - External credit bureau data
   - Economic indicator APIs
   - Geospatial risk factors

This framework provides a solid foundation for implementing IFRS9-compliant credit risk models with modern machine learning techniques.