# Credit Risk Modelling: PD, LGD & EAD with Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/yashika/credit-risk-modelling)](https://github.com/yashika/credit-risk-modelling/commits/main)

Comprehensive credit risk modeling framework implementing IFRS9 compliance with Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD) models using machine learning techniques.

## 📊 Project Overview

This repository contains a complete credit risk modeling solution that implements the IFRS 9 regulatory framework for financial institutions. The framework includes all three key components of credit risk modeling:

1. **Probability of Default (PD)** - Likelihood of borrower default
2. **Loss Given Default (LGD)** - Loss severity if default occurs
3. **Exposure at Default (EAD)** - Exposure amount at time of default

The implementation follows best practices for credit risk modeling with a focus on:
- Memory-efficient processing of large datasets using Dask
- Comprehensive feature engineering across multiple dimensions
- Multiple modeling approaches for robust predictions
- Model explainability using SHAP values
- Interactive dashboard for result visualization
- IFRS9 compliance for regulatory reporting

## 🏗️ Project Structure

```
├── data/                        # Raw quarterly datasets (2023-2024)
│   ├── 2023Q1/                  # Q1 2023 data
│   ├── 2023Q2/                  # Q2 2023 data
│   ├── 2023Q3/                  # Q3 2023 data
│   ├── 2023Q4/                  # Q4 2023 data
│   ├── 2024Q1/                  # Q1 2024 data
│   ├── 2024Q2/                  # Q2 2024 data
│   ├── 2024Q3/                  # Q3 2024 data
│   └── 2024Q4/                  # Q4 2024 data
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
│   └── model_explainability.py
├── dashboard/                   # Streamlit risk dashboard
│   ├── risk_dashboard.py
│   └── README.md
├── README.md                    # Project documentation
└── requirements.txt             # Python package dependencies
```

## 🚀 Key Features

### Data Processing
- **Large Dataset Handling**: Uses Dask for memory-efficient processing of multi-gigabyte datasets
- **Data Integration**: Merges 2023 Q1–Q4 + 2024 Q1–Q4 datasets into a consolidated dataset
- **Data Quality**: Handles missing values, outliers, and categorical encoding
- **Efficient Storage**: Stores processed data in Parquet format for faster loading
- **Sampling**: Optional sampling of 10,000 loans for modeling while maintaining realistic distribution

### Feature Engineering
- **Borrower Features**: Credit score bins, income/DTI buckets
- **Loan Features**: LTV categories, interest rate spread, loan term
- **Behavioral Features**: Rolling delinquency counts, prepayments, modifications
- **Time Features**: Loan age, quarter/year, seasonal trends
- **Macroeconomic Overlay**: Unemployment rate, CPI, housing price index

### Probability of Default (PD) Modeling
- **Target**: Loan default (binary: 1 if 90+ days delinquent, 0 otherwise)
- **Models**:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - Survival Analysis (Cox model for time-to-default)
- **Evaluation Metrics**: ROC-AUC, KS Statistic, Gini Coefficient

### Loss Given Default (LGD) Modeling
- **Target**: Percentage of loan not recovered after default
- **Models**:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation Metrics**: RMSE, MAE, R²

### Exposure at Default (EAD) Modeling
- **Target**: Outstanding balance at default
- **Models**:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation Metrics**: RMSE, MAPE

### Expected Credit Loss (ECL) Calculation
- **Formula**: ECL = PD × LGD × EAD per loan
- **Aggregation**: By portfolio segments
- **Visualization**: High-risk groups identification
- **Comparison**: 2023 vs 2024 results
- **Analysis**: Model stability & drift analysis

### Model Explainability & Monitoring
- **SHAP Values**: Feature importance for all models
- **Risk Dashboards**: Interactive Streamlit dashboard
- **Model Monitoring**: Performance tracking over time

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yashika/credit-risk-modelling.git
cd credit-risk-modelling

# Install dependencies
pip install -r requirements.txt
```

### Additional Dependencies

Some components may require additional installations:

```bash
# For SHAP explainability (if not installed via requirements.txt)
pip install shap

# For survival analysis
pip install lifelines

# For dashboard
pip install streamlit plotly
```

## ▶️ Usage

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

### Interactive Dashboard
```bash
# Run interactive risk dashboard
streamlit run dashboard/risk_dashboard.py
```

### Jupyter Notebooks
```bash
# Start Jupyter for interactive analysis
jupyter notebook
```

Navigate to:
- `notebooks/credit_risk_eda.ipynb` for exploratory data analysis
- `notebooks/modeling_pipeline.ipynb` for complete modeling pipeline

## 📈 Model Performance

### PD Models (Best: XGBoost)
- **ROC-AUC**: ~0.50
- **KS Statistic**: ~0.17
- **Gini Coefficient**: ~0.01

### LGD Models (Best: Linear Regression)
- **RMSE**: ~0.074
- **MAE**: ~0.029
- **R²**: ~-0.003

### EAD Models (Best: Linear Regression)
- **RMSE**: ~$37,000
- **MAPE**: ~18%
- **R²**: ~0.05

*Note: Performance metrics are based on synthetic data for demonstration purposes. Actual performance will vary with real data.*

## 📊 Dashboard Features

The interactive Streamlit dashboard provides:

- **Portfolio Overview**: Key metrics and ECL distribution
- **PD Analysis**: Default probability analysis by risk factors
- **LGD Analysis**: Loss given default analysis
- **EAD Analysis**: Exposure at default analysis
- **ECL Analysis**: Expected credit loss analysis
- **Model Monitoring**: Performance stability and drift analysis

To run the dashboard:
```bash
streamlit run dashboard/risk_dashboard.py
```

## 📁 Output Files

- `credit_risk_features.parquet` - Engineered features dataset
- `pd_model_roc_curves.png` - PD model ROC curves comparison
- `lgd_actual_vs_predicted.png` - LGD model performance visualization
- `ead_actual_vs_predicted.png` - EAD model performance visualization
- `ecl_results.parquet` - Detailed ECL calculation results
- Various SHAP visualization files for model explainability

## 📚 IFRS9 Compliance

This framework aligns with IFRS9 requirements:
- **Stage 1-3 classification** through PD modeling
- **Lifetime ECL calculation** using PD, LGD, and EAD
- **Forward-looking information** through macroeconomic overlays
- **Model validation and monitoring** for regulatory compliance

## 🛠️ Technology Stack

- **Python 3.8+** - Primary programming language
- **Pandas/NumPy** - Data manipulation and numerical computing
- **Scikit-learn** - Traditional machine learning algorithms
- **XGBoost** - Gradient boosting framework
- **Lifelines** - Survival analysis
- **Dask** - Distributed computing for large datasets
- **SHAP** - Model explainability
- **Streamlit** - Interactive dashboard
- **Plotly** - Advanced visualizations
- **Matplotlib/Seaborn** - Statistical visualizations

## 🎯 Next Steps for Production Deployment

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

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

Yashika - [yashika@example.com](mailto:yashika@example.com)

Project Link: [https://github.com/yashika/credit-risk-modelling](https://github.com/yashika/credit-risk-modelling)

## 🙏 Acknowledgments

- Financial institutions implementing IFRS 9 compliance
- Machine learning practitioners in the financial services industry
- Open source contributors to the Python data science ecosystem