"""
Example script demonstrating how to use the engineered features for credit risk modeling
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

def load_and_prepare_data():
    """
    Load the engineered features and prepare for modeling
    """
    print("Loading engineered features...")
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} rows with {len(df.columns)} features")
        
        # For demonstration, let's create a synthetic target variable
        # In practice, this would be derived from actual default events
        np.random.seed(42)
        # Create a target based on some of the risk factors
        risk_score = (
            (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
            (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
            (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0)
        )
        # Add some noise
        noise = np.random.normal(0, 1, len(df))
        # Create binary target (0 = no default, 1 = default)
        df['default_target'] = ((risk_score + noise) > np.percentile(risk_score + noise, 80)).astype(int)
        
        print(f"Default rate: {df['default_target'].mean():.2%}")
        return df
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def prepare_features(df):
    """
    Prepare features for modeling by selecting relevant columns and handling encoding
    """
    print("Preparing features for modeling...")
    
    # Select feature columns (exclude original raw data columns and target)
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
    y = df['default_target']
    
    # Handle missing values
    # For numerical columns, fill with median
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        X[col] = X[col].fillna(X[col].median())
    
    # For categorical columns, fill with mode or 'Unknown'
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
    
    # Handle categorical encoding
    # For this example, we'll use pandas get_dummies
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    # Handle any remaining NaN values
    X_encoded = X_encoded.fillna(0)
    
    print(f"Prepared {X_encoded.shape[1]} features for modeling")
    return X_encoded, y

def train_pd_models(X, y):
    """
    Train example PD models
    """
    print("Training PD models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Model 1: Logistic Regression
    print("\n1. Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    
    # Predictions
    lr_pred = lr_model.predict(X_test)
    lr_pred_proba = lr_model.predict_proba(X_test)[:, 1]
    
    # Evaluation
    lr_auc = roc_auc_score(y_test, lr_pred_proba)
    print(f"Logistic Regression AUC: {lr_auc:.4f}")
    
    # Model 2: Random Forest
    print("\n2. Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Predictions
    rf_pred = rf_model.predict(X_test)
    rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    # Evaluation
    rf_auc = roc_auc_score(y_test, rf_pred_proba)
    print(f"Random Forest AUC: {rf_auc:.4f}")
    
    return lr_model, rf_model, X_test, y_test

def feature_importance_analysis(model, feature_names):
    """
    Analyze feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        print("\nTop 10 Most Important Features:")
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(importance_df.head(10))

def main():
    """
    Main function to demonstrate the modeling workflow
    """
    print("Credit Risk Modeling Example")
    print("=" * 50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    if df is None:
        return
    
    # Prepare features
    X, y = prepare_features(df)
    
    # Train models
    lr_model, rf_model, X_test, y_test = train_pd_models(X, y)
    
    # Feature importance analysis
    feature_importance_analysis(rf_model, X.columns)
    
    print("\n" + "=" * 50)
    print("Modeling example completed successfully!")
    print("=" * 50)
    print("\nNext steps for full implementation:")
    print("1. Define actual default events from historical data")
    print("2. Implement LGD and EAD models")
    print("3. Add cross-validation and hyperparameter tuning")
    print("4. Implement model validation and monitoring")
    print("5. Add regulatory reporting features")

if __name__ == "__main__":
    main()