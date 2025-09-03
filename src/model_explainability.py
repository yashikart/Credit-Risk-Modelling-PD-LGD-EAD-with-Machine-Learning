"""
Model Explainability Script
Uses SHAP values to show top features driving PD/LGD/EAD predictions.

Includes:
- SHAP analysis for PD, LGD, and EAD models
- Feature importance visualization
- Risk dashboard components
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Try to import SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Please install with: pip install shap")

def load_and_prepare_data():
    """
    Load the engineered features and prepare for explainability analysis
    """
    print("Loading engineered features for explainability analysis...")
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} rows with {len(df.columns)} features")
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def prepare_features_for_explainability(df):
    """
    Prepare features for SHAP analysis
    """
    print("Preparing features for SHAP analysis...")
    
    # Select feature columns for modeling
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
    
    # Select features
    X = df[feature_columns].copy()
    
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
    
    print(f"Prepared {X_encoded.shape[1]} features for SHAP analysis")
    return X_encoded

def create_synthetic_targets(df):
    """
    Create synthetic targets for demonstration purposes
    """
    print("Creating synthetic targets for SHAP analysis...")
    
    np.random.seed(42)
    
    # Create synthetic PD target
    risk_score = (
        (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
        (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
        (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0)
    )
    risk_normalized = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
    df['pd_target'] = ((risk_normalized + np.random.normal(0, 0.1, len(df))) > 0.7).astype(int)
    
    # Create synthetic LGD target
    loss_severity_score = (
        (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
        (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
        (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0)
    )
    loss_normalized = (loss_severity_score - loss_severity_score.min()) / (loss_severity_score.max() - loss_severity_score.min())
    df['lgd_target'] = np.clip(loss_normalized + np.random.normal(0, 0.1, len(df)), 0, 1)
    
    # Create synthetic EAD target
    if 8 in df.columns:
        base_balance = pd.to_numeric(df[8], errors='coerce').fillna(200000)
    else:
        base_balance = np.full(len(df), 200000.0)
    
    adjustment_factor = (
        1.0 + 
        (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) * 0.1 +
        (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) * 0.05
    )
    noise = np.random.normal(1.0, 0.2, len(df))
    df['ead_target'] = np.clip(base_balance * adjustment_factor * noise, 1000, 2000000)
    
    return df

def explain_pd_model(X, y):
    """
    Explain PD model using SHAP
    """
    if not SHAP_AVAILABLE:
        print("Skipping PD model explanation (SHAP not available)")
        return
    
    print("\n1. Explaining PD Model with SHAP...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a simple model for demonstration
    model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:100])  # Use subset for performance
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values[1], X_test[:100], show=False)  # For binary classification, use class 1
    plt.tight_layout()
    plt.savefig('pd_shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot dependence plots for top features
    feature_names = X.columns
    if len(feature_names) > 0:
        top_features = feature_names[:5]  # Top 5 features
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, feature in enumerate(top_features):
            if i < len(axes):
                shap.dependence_plot(feature, shap_values[1], X_test[:100], ax=axes[i], show=False)
        
        # Remove extra subplot
        if len(top_features) < 6:
            fig.delaxes(axes[5])
        
        plt.tight_layout()
        plt.savefig('pd_shap_dependence.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("PD model explanation completed")

def explain_lgd_model(X, y):
    """
    Explain LGD model using SHAP
    """
    if not SHAP_AVAILABLE:
        print("Skipping LGD model explanation (SHAP not available)")
        return
    
    print("\n2. Explaining LGD Model with SHAP...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a simple model for demonstration
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:100])  # Use subset for performance
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test[:100], show=False)
    plt.tight_layout()
    plt.savefig('lgd_shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot dependence plots for top features
    feature_names = X.columns
    if len(feature_names) > 0:
        top_features = feature_names[:5]  # Top 5 features
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, feature in enumerate(top_features):
            if i < len(axes):
                shap.dependence_plot(feature, shap_values, X_test[:100], ax=axes[i], show=False)
        
        # Remove extra subplot
        if len(top_features) < 6:
            fig.delaxes(axes[5])
        
        plt.tight_layout()
        plt.savefig('lgd_shap_dependence.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("LGD model explanation completed")

def explain_ead_model(X, y):
    """
    Explain EAD model using SHAP
    """
    if not SHAP_AVAILABLE:
        print("Skipping EAD model explanation (SHAP not available)")
        return
    
    print("\n3. Explaining EAD Model with SHAP...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a simple model for demonstration
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:100])  # Use subset for performance
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test[:100], show=False)
    plt.tight_layout()
    plt.savefig('ead_shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot dependence plots for top features
    feature_names = X.columns
    if len(feature_names) > 0:
        top_features = feature_names[:5]  # Top 5 features
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, feature in enumerate(top_features):
            if i < len(axes):
                shap.dependence_plot(feature, shap_values, X_test[:100], ax=axes[i], show=False)
        
        # Remove extra subplot
        if len(top_features) < 6:
            fig.delaxes(axes[5])
        
        plt.tight_layout()
        plt.savefig('ead_shap_dependence.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("EAD model explanation completed")

def create_risk_dashboard_components(df):
    """
    Create components for risk dashboard
    """
    print("\n4. Creating risk dashboard components...")
    
    # Create summary statistics
    summary_stats = {
        'total_loans': len(df),
        'default_rate': df['pd_target'].mean() if 'pd_target' in df.columns else 0,
        'avg_lgd': df['lgd_target'].mean() if 'lgd_target' in df.columns else 0,
        'avg_ead': df['ead_target'].mean() if 'ead_target' in df.columns else 0,
    }
    
    # Create risk distribution plots
    if 'Credit_Score_Bin' in df.columns:
        plt.figure(figsize=(12, 4))
        
        # PD by credit score
        plt.subplot(1, 3, 1)
        df.groupby('Credit_Score_Bin')['pd_target'].mean().plot(kind='bar')
        plt.title('Default Rate by Credit Score')
        plt.ylabel('Default Rate')
        plt.xticks(rotation=45)
        
        # LGD by credit score
        plt.subplot(1, 3, 2)
        df.groupby('Credit_Score_Bin')['lgd_target'].mean().plot(kind='bar')
        plt.title('Average LGD by Credit Score')
        plt.ylabel('LGD')
        plt.xticks(rotation=45)
        
        # EAD by credit score
        plt.subplot(1, 3, 3)
        df.groupby('Credit_Score_Bin')['ead_target'].mean().plot(kind='bar')
        plt.title('Average EAD by Credit Score')
        plt.ylabel('EAD ($)')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('risk_dashboard_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Risk dashboard components created")

def main():
    """
    Main function to execute the model explainability pipeline
    """
    print("Model Explainability Analysis")
    print("=" * 50)
    
    if not SHAP_AVAILABLE:
        print("SHAP library not available. Please install with: pip install shap")
        return
    
    # Load and prepare data
    df = load_and_prepare_data()
    if df is None:
        return
    
    # Create synthetic targets
    df = create_synthetic_targets(df)
    
    # Prepare features for explainability
    X = prepare_features_for_explainability(df)
    
    # Explain PD model
    if 'pd_target' in df.columns:
        explain_pd_model(X, df['pd_target'])
    
    # Explain LGD model
    if 'lgd_target' in df.columns:
        explain_lgd_model(X, df['lgd_target'])
    
    # Explain EAD model
    if 'ead_target' in df.columns:
        explain_ead_model(X, df['ead_target'])
    
    # Create risk dashboard components
    create_risk_dashboard_components(df)
    
    print("\n" + "="*50)
    print("Model Explainability Analysis completed successfully!")
    print("="*50)
    print("\nOutput files created:")
    print("- pd_shap_summary.png - PD model feature importance")
    print("- pd_shap_dependence.png - PD model feature dependence")
    print("- lgd_shap_summary.png - LGD model feature importance")
    print("- lgd_shap_dependence.png - LGD model feature dependence")
    print("- ead_shap_summary.png - EAD model feature importance")
    print("- ead_shap_dependence.png - EAD model feature dependence")
    print("- risk_dashboard_summary.png - Risk dashboard components")
    print("\nNext steps:")
    print("1. Install Streamlit for interactive dashboard")
    print("2. Create full dashboard application")
    print("3. Add model monitoring components")
    print("4. Implement real-time explainability")

if __name__ == "__main__":
    main()