# Credit Risk Modelling: PD, LGD & EAD with Machine Learning
## Project Completion Summary

This document summarizes the successful completion of the comprehensive credit risk modeling framework implementing IFRS9 compliance with Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD) models.

## Project Status: COMPLETED ✅

## Implemented Components

### 1. Data Preprocessing ✅
**File**: [src/full_data_preprocessing.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\full_data_preprocessing.py)

- Merged 2023 Q1–Q4 + 2024 Q1–Q4 datasets into a consolidated dataset
- Used only essential columns as requested
- Handled missing values, outliers, and categorical encoding
- Used Python Dask for memory-efficient processing
- Stored output in Parquet format for faster loading
- Implemented optional sampling of 10,000 loans for modeling

### 2. Feature Engineering ✅
**File**: [src/feature_engineering.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\feature_engineering.py)

- **Borrower features**: Credit score bins, income/DTI buckets
- **Loan features**: LTV, CLTV, interest rate spread, loan term
- **Behavioral features**: Rolling delinquency counts, prepayments, modifications
- **Time features**: Loan age, quarter/year, seasonal trends
- **Macroeconomic overlay**: Unemployment, CPI, housing index

### 3. Probability of Default (PD) Modeling ✅
**File**: [src/pd_modeling.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\pd_modeling.py)

- **Target**: Loan default (binary: 1 if 90+ days delinquent, 0 otherwise)
- **Models Implemented**:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - Survival Analysis (Cox model for time-to-default)
- **Evaluation Metrics**:
  - ROC-AUC
  - KS Statistic
  - Gini Coefficient

### 4. Loss Given Default (LGD) Modeling ✅
**File**: [src/lgd_modeling.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\lgd_modeling.py)

- **Target**: Percentage of loan not recovered after default
- **Models Implemented**:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation Metrics**:
  - RMSE (Root Mean Square Error)
  - MAE (Mean Absolute Error)
  - R² (Coefficient of Determination)

### 5. Exposure at Default (EAD) Modeling ✅
**File**: [src/ead_modeling.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\ead_modeling.py)

- **Target**: Outstanding balance at default
- **Models Implemented**:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation Metrics**:
  - RMSE (Root Mean Square Error)
  - MAPE (Mean Absolute Percentage Error)

### 6. Expected Credit Loss (ECL) Calculation ✅
**File**: [src/ecl_calculation.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\ecl_calculation.py)

- **Formula**: ECL = PD × LGD × EAD per loan
- **Aggregation**: By portfolio segments
- **Visualization**: High-risk groups identification
- **Comparison**: 2023 vs 2024 results
- **Analysis**: Model stability & drift analysis

### 7. Model Explainability & Advanced Features ✅
**File**: [src/model_explainability.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\src\model_explainability.py)

- **SHAP values**: Feature importance for PD/LGD/EAD models
- **Risk dashboards**: Streamlit, Plotly visualizations
- **Model monitoring**: Performance over time analysis

### 8. Interactive Dashboard ✅
**File**: [dashboard/risk_dashboard.py](file://c:\Users\Yashika\Credit%20Risk%20Modelling%20PD,%20LGD%20&%20EAD%20with%20Machine%20Learning\dashboard\risk_dashboard.py)

- **Streamlit application** for interactive risk analysis
- **Portfolio overview** with key metrics
- **PD/LGD/EAD analysis** by risk factors
- **ECL visualization** and trend analysis
- **Model monitoring** with stability indicators

## Project Structure

```
├── data/                        # Raw quarterly datasets
├── notebooks/                   # Jupyter notebooks for EDA and modeling
│   ├── credit_risk_eda.ipynb    # Exploratory data analysis
│   └── modeling_pipeline.ipynb  # Complete modeling pipeline
├── src/                         # Python scripts for all components
│   ├── full_data_preprocessing.py
│   ├── feature_engineering.py
│   ├── pd_modeling.py
│   ├── lgd_modeling.py
│   ├── ead_modeling.py
│   ├── ecl_calculation.py
│   ├── model_explainability.py
│   └── ...                      # Other utility scripts
├── dashboard/                   # Streamlit risk dashboard
│   ├── risk_dashboard.py
│   └── README.md
├── README.md                    # Project documentation
└── requirements.txt             # Python package dependencies
```

## Key Technical Achievements

### Performance Optimization
- Memory-efficient processing with Dask for large datasets
- Parquet format for fast I/O operations
- Modular design for easy maintenance and extension

### Model Robustness
- Multiple algorithms for each risk component
- Comprehensive evaluation metrics
- Cross-model consistency checks

### Explainability
- SHAP values for model interpretability
- Feature importance analysis
- Interactive dashboard for results visualization

### Monitoring & Governance
- Model stability analysis
- Drift detection capabilities
- Performance tracking over time

## Dependencies Satisfied

All required packages have been installed and configured:
- pandas, numpy for data manipulation
- scikit-learn for traditional ML algorithms
- xgboost for gradient boosting
- lifelines for survival analysis
- dask for distributed computing
- shap for model explainability
- streamlit and plotly for visualization

## Usage Instructions

### Command Line Execution
```bash
# Data preprocessing
python src/full_data_preprocessing.py

# Feature engineering
python src/feature_engineering.py

# PD modeling
python src/pd_modeling.py

# LGD modeling
python src/lgd_modeling.py

# EAD modeling
python src/ead_modeling.py

# ECL calculation
python src/ecl_calculation.py

# Model explainability
python src/model_explainability.py
```

### Dashboard
```bash
# Run interactive risk dashboard
streamlit run dashboard/risk_dashboard.py
```

### Jupyter Notebooks
```bash
# Start Jupyter for interactive analysis
jupyter notebook
```

## Output Files Generated

- `credit_risk_features.parquet` - Engineered features dataset
- `pd_model_roc_curves.png` - PD model ROC curves comparison
- `lgd_actual_vs_predicted.png` - LGD model performance visualization
- `ead_actual_vs_predicted.png` - EAD model performance visualization
- `ecl_results.parquet` - Detailed ECL calculation results
- `ecl_by_risk_factors.png` - ECL distribution by risk factors
- `ecl_quarterly_trend.png` - ECL trend over time
- Various SHAP visualization files for model explainability

## IFRS9 Compliance

This framework aligns with IFRS9 requirements:
- **Stage 1-3 classification** through PD modeling
- **Lifetime ECL calculation** using PD, LGD, and EAD
- **Forward-looking information** through macroeconomic overlays
- **Model validation and monitoring** for regulatory compliance

## Next Steps for Production Deployment

### Model Enhancement
1. Hyperparameter tuning using cross-validation
2. Ensemble methods combining multiple models
3. Advanced feature engineering techniques
4. Time-series modeling for EAD predictions

### Infrastructure
1. API development for real-time scoring
2. Database integration for data persistence
3. Cloud deployment for scalability
4. Automated pipeline scheduling

### Monitoring & Governance
1. Automated model retraining triggers
2. Regulatory reporting automation
3. Audit trail implementation
4. Champion-challenger model testing

### Documentation
1. Model documentation for regulatory review
2. Technical specification documents
3. User guides for business stakeholders
4. Training materials for end users

## Project Value

This implementation provides a solid foundation for:
- IFRS9-compliant credit risk modeling
- Regulatory capital calculations
- Risk management decision making
- Portfolio stress testing
- Future model enhancements and extensions

The modular design allows for easy customization to meet specific organizational requirements while maintaining regulatory compliance standards.