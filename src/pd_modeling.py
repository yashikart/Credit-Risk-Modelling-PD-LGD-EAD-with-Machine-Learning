"""
Probability of Default (PD) Modeling Script
Implements multiple models for loan default prediction with comprehensive evaluation.

Models:
- Logistic Regression
- Random Forest
- XGBoost
- Survival Analysis (Cox model for time-to-default)

Evaluation Metrics:
- ROC-AUC
- KS Statistic
- Gini Coefficient
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# For survival analysis
try:
    from lifelines import CoxPHFitter
    SURVIVAL_AVAILABLE = True
except ImportError:
    SURVIVAL_AVAILABLE = False
    print("lifelines not available. Survival analysis will be skipped.")

def load_and_prepare_data():
    """
    Load the engineered features and prepare for PD modeling
    """
    print("Loading engineered features for PD modeling...")
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} rows with {len(df.columns)} features")
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def define_default_target(df):
    """
    Define default target variable (1 if 90+ days delinquent, 0 otherwise)
    
    For this example, we'll create a synthetic target based on risk factors.
    In practice, this would be derived from actual delinquency data.
    """
    print("Defining default target variable (90+ days delinquent)...")
    
    # Create a synthetic default target based on risk factors
    np.random.seed(42)
    
    # Risk factors that typically lead to default
    risk_score = (
        (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
        (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
        (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0) +
        (df['Interest_Rate_Category'].cat.codes if 'Interest_Rate_Category' in df.columns else 0)
    )
    
    # Add some noise
    noise = np.random.normal(0, 1, len(df))
    
    # Create binary target (0 = no default, 1 = default)
    # Set threshold to create approximately 10% default rate
    df['default_90plus'] = ((risk_score + noise) > np.percentile(risk_score + noise, 90)).astype(int)
    
    print(f"Default rate (90+ days delinquent): {df['default_90plus'].mean():.2%}")
    return df

def prepare_features_for_modeling(df):
    """
    Prepare features for modeling by selecting relevant columns and handling encoding
    """
    print("Preparing features for PD modeling...")
    
    # Select feature columns for PD modeling
    feature_columns = [
        'Credit_Score_Bin',
        'DTI_Bucket', 
        'LTV_Category',
        'Interest_Rate_Category',
        'Loan_Term_Category',
        'Season',
        'Economic_Condition',
        'Year',
        'Quarter_Num',
        'Unemployment_Rate',
        'CPI',
        'Housing_Price_Index',
        'Interest_Rate_Spread'
    ]
    
    # Filter to only columns that exist in the dataframe
    feature_columns = [col for col in feature_columns if col in df.columns]
    
    # Select features and target
    X = df[feature_columns].copy()
    y = df['default_90plus']
    
    # Handle missing values
    # For numerical columns, fill with median
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        X[col] = X[col].fillna(X[col].median())
    
    # For categorical columns, fill with mode
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        if X[col].isna().any():
            mode_value = X[col].mode()
            if not mode_value.empty:
                X[col] = X[col].fillna(mode_value[0])
            else:
                # Add 'Unknown' category if it doesn't exist
                if hasattr(X[col], 'cat'):
                    if 'Unknown' not in X[col].cat.categories:
                        X[col] = X[col].cat.add_categories(['Unknown'])
                    X[col] = X[col].fillna('Unknown')
                else:
                    X[col] = X[col].fillna('Unknown')
    
    # Handle categorical encoding using pandas get_dummies
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    # Handle any remaining NaN values
    X_encoded = X_encoded.fillna(0)
    
    print(f"Prepared {X_encoded.shape[1]} features for PD modeling")
    return X_encoded, y

def calculate_ks_statistic(y_true, y_pred_proba):
    """
    Calculate KS statistic for binary classification
    """
    # Create dataframe with actual and predicted values
    data = pd.DataFrame({'actual': y_true, 'pred': y_pred_proba})
    
    # Sort by predicted probability
    data = data.sort_values('pred')
    
    # Calculate cumulative distributions
    bads = data[data['actual'] == 1]
    goods = data[data['actual'] == 0]
    
    # Calculate cumulative percentages
    bad_count = len(bads)
    good_count = len(goods)
    
    if bad_count == 0 or good_count == 0:
        return 0
    
    # Create cumulative distribution functions
    bad_cumsum = np.arange(1, bad_count + 1) / bad_count
    good_cumsum = np.arange(1, good_count + 1) / good_count
    
    # For KS calculation, we need to align the distributions
    # This is a simplified approach - in practice, you might want to use a more sophisticated method
    # Here we'll use the sklearn approach which is more robust
    
    # Alternative simpler approach for KS statistic
    # Using the fact that KS = max(|F1(x) - F2(x)|)
    # Where F1 and F2 are the empirical distribution functions
    
    # Sort predictions for each class
    bad_scores = bads['pred'].values
    good_scores = goods['pred'].values
    
    # Create combined scores and labels
    all_scores = np.concatenate([bad_scores, good_scores])
    all_labels = np.concatenate([np.ones(len(bad_scores)), np.zeros(len(good_scores))])
    
    # Sort by scores
    sorted_indices = np.argsort(all_scores)
    sorted_labels = all_labels[sorted_indices]
    
    # Calculate cumulative distributions
    cum_bad = np.cumsum(sorted_labels) / bad_count if bad_count > 0 else np.zeros(len(sorted_labels))
    cum_good = np.cumsum(1 - sorted_labels) / good_count if good_count > 0 else np.zeros(len(sorted_labels))
    
    # KS statistic is the maximum difference
    ks_stat = np.max(np.abs(cum_bad - cum_good)) if len(cum_bad) > 0 and len(cum_good) > 0 else 0
    
    return ks_stat

def calculate_gini_coefficient(y_true, y_pred_proba):
    """
    Calculate Gini coefficient from ROC-AUC
    Gini = 2*AUC - 1
    """
    auc = roc_auc_score(y_true, y_pred_proba)
    gini = 2 * auc - 1
    return gini

def evaluate_model(y_true, y_pred_proba, model_name):
    """
    Evaluate model performance with all required metrics
    """
    # ROC-AUC
    auc = roc_auc_score(y_true, y_pred_proba)
    
    # KS Statistic
    ks_stat = calculate_ks_statistic(y_true, y_pred_proba)
    
    # Gini Coefficient
    gini = calculate_gini_coefficient(y_true, y_pred_proba)
    
    print(f"\n{model_name} Performance:")
    print(f"  ROC-AUC: {auc:.4f}")
    print(f"  KS Statistic: {ks_stat:.4f}")
    print(f"  Gini Coefficient: {gini:.4f}")
    
    return {
        'model': model_name,
        'roc_auc': auc,
        'ks_statistic': ks_stat,
        'gini_coefficient': gini
    }

def plot_roc_curves(results):
    """
    Plot ROC curves for all models
    """
    plt.figure(figsize=(10, 8))
    
    for result in results:
        if 'fpr' in result and 'tpr' in result:
            plt.plot(result['fpr'], result['tpr'], 
                    label=f"{result['model']} (AUC = {result['roc_auc']:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for PD Models')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('pd_model_roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

def train_logistic_regression(X_train, X_test, y_train, y_test):
    """
    Train Logistic Regression model
    """
    print("\n1. Training Logistic Regression...")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred_proba, "Logistic Regression")
    
    # Calculate ROC curve for plotting
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    metrics['fpr'] = fpr
    metrics['tpr'] = tpr
    
    return model, metrics

def train_random_forest(X_train, X_test, y_train, y_test):
    """
    Train Random Forest model
    """
    print("\n2. Training Random Forest...")
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred_proba, "Random Forest")
    
    # Calculate ROC curve for plotting
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    metrics['fpr'] = fpr
    metrics['tpr'] = tpr
    
    return model, metrics

def train_xgboost(X_train, X_test, y_train, y_test):
    """
    Train XGBoost model
    """
    print("\n3. Training XGBoost...")
    
    # Train model
    model = xgb.XGBClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred_proba, "XGBoost")
    
    # Calculate ROC curve for plotting
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    metrics['fpr'] = fpr
    metrics['tpr'] = tpr
    
    return model, metrics

def train_survival_analysis(df):
    """
    Train Survival Analysis (Cox model) for time-to-default
    """
    if not SURVIVAL_AVAILABLE:
        print("\n4. Survival Analysis - Skipped (lifelines not available)")
        return None, None
    
    print("\n4. Training Survival Analysis (Cox Model)...")
    
    # For survival analysis, we need time-to-event data
    # Create synthetic time data for demonstration
    np.random.seed(42)
    
    # Create survival data
    df_survival = df.copy()
    
    # Time to default (in months) - censored for non-defaults
    # For defaults: time to default between 1-60 months
    # For non-defaults: censored at 60 months
    df_survival['time_to_default'] = np.where(
        df_survival['default_90plus'] == 1,
        np.random.uniform(1, 60, len(df_survival)),
        60  # Censored at 60 months for non-defaults
    )
    
    df_survival['default_event'] = df_survival['default_90plus']
    
    # Select features for survival analysis
    survival_features = [
        'Credit_Score_Bin_Good',
        'Credit_Score_Bin_Very_Good',
        'Credit_Score_Bin_Excellent',
        'DTI_Bucket_Moderate',
        'DTI_Bucket_High',
        'DTI_Bucket_Very_High',
        'LTV_Category_Moderate',
        'LTV_Category_High',
        'LTV_Category_Very_High',
        'Interest_Rate_Category_Moderate',
        'Interest_Rate_Category_High',
        'Interest_Rate_Category_Very_High'
    ]
    
    # Filter to available features
    survival_features = [col for col in survival_features if col in df_survival.columns]
    
    # Prepare data for Cox model
    cox_data = df_survival[survival_features + ['time_to_default', 'default_event']].copy()
    
    # Handle missing values
    cox_data = cox_data.fillna(cox_data.median())
    
    try:
        # Train Cox model
        cph = CoxPHFitter()
        cph.fit(cox_data, duration_col='time_to_default', event_col='default_event')
        
        print("Survival Analysis (Cox Model) trained successfully")
        print("Top 5 Risk Factors:")
        coef_df = cph.summary['coef'].sort_values(key=abs, ascending=False)
        for i, (feature, coef) in enumerate(coef_df.head().items()):
            print(f"  {i+1}. {feature}: {coef:.4f}")
        
        return cph, {"model": "Survival Analysis (Cox)"}
    
    except Exception as e:
        print(f"Error training Survival Analysis: {e}")
        return None, None

def compare_models(results):
    """
    Compare all models and identify the best performer
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame(results)
    if not comparison_df.empty:
        comparison_df = comparison_df[['model', 'roc_auc', 'ks_statistic', 'gini_coefficient']]
        
        # Sort by ROC-AUC
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        print(comparison_df.to_string(index=False))
        
        # Identify best model
        best_model = comparison_df.iloc[0]
        print(f"\nBest Model: {best_model['model']} (ROC-AUC: {best_model['roc_auc']:.4f})")
    
    print("="*60)

def main():
    """
    Main function to execute the PD modeling pipeline
    """
    print("Probability of Default (PD) Modeling")
    print("=" * 50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    if df is None:
        return
    
    # Define default target
    df = define_default_target(df)
    
    # Prepare features for modeling
    X, y = prepare_features_for_modeling(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train):,} samples")
    print(f"Test set size: {len(X_test):,} samples")
    print(f"Default rate in training set: {y_train.mean():.2%}")
    print(f"Default rate in test set: {y_test.mean():.2%}")
    
    # Train and evaluate models
    results = []
    
    # 1. Logistic Regression
    lr_model, lr_metrics = train_logistic_regression(X_train, X_test, y_train, y_test)
    results.append(lr_metrics)
    
    # 2. Random Forest
    rf_model, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)
    results.append(rf_metrics)
    
    # 3. XGBoost
    xgb_model, xgb_metrics = train_xgboost(X_train, X_test, y_train, y_test)
    results.append(xgb_metrics)
    
    # 4. Survival Analysis
    cox_model, cox_metrics = train_survival_analysis(df)
    if cox_metrics:
        results.append(cox_metrics)
    
    # Compare models
    compare_models(results)
    
    # Plot ROC curves
    plot_roc_curves(results)
    
    print("\n" + "="*50)
    print("PD Modeling completed successfully!")
    print("="*50)
    print("\nOutput files created:")
    print("- pd_model_roc_curves.png - ROC curves comparison")
    print("\nNext steps:")
    print("1. Perform hyperparameter tuning for top models")
    print("2. Implement cross-validation")
    print("3. Add model interpretability (SHAP values)")
    print("4. Implement model monitoring and validation")
    print("5. Create regulatory reporting")

if __name__ == "__main__":
    main()