"""
Loss Given Default (LGD) Modeling Script
Implements multiple regression models for predicting loss severity after default.

Models:
- Linear Regression
- Random Forest Regressor
- Gradient Boosting

Evaluation Metrics:
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """
    Load the engineered features and prepare for LGD modeling
    """
    print("Loading engineered features for LGD modeling...")
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} rows with {len(df.columns)} features")
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def define_lgd_target(df):
    """
    Define LGD target variable (percentage of loan not recovered after default)
    
    For this example, we'll create a synthetic LGD based on risk factors.
    In practice, this would be calculated as: LGD = 1 - (Recovery / UPB at Default)
    """
    print("Defining LGD target variable (percentage of loan not recovered)...")
    
    # Create a synthetic LGD target based on risk factors
    np.random.seed(42)
    
    # Risk factors that typically lead to higher losses
    loss_severity_score = (
        (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
        (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
        (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0) +
        (df['Property_Type'].cat.codes if 'Property_Type' in df.columns else 0)
    )
    
    # Normalize to 0-1 range and add some noise
    loss_severity_normalized = (loss_severity_score - loss_severity_score.min()) / (loss_severity_score.max() - loss_severity_score.min())
    noise = np.random.normal(0, 0.1, len(df))
    
    # Create LGD values between 0 and 1 (0% to 100% loss)
    df['lgd'] = np.clip(loss_severity_normalized + noise * 0.5, 0, 1)
    
    print(f"LGD range: {df['lgd'].min():.2%} - {df['lgd'].max():.2%}")
    print(f"Mean LGD: {df['lgd'].mean():.2%}")
    return df

def prepare_features_for_modeling(df):
    """
    Prepare features for modeling by selecting relevant columns and handling encoding
    """
    print("Preparing features for LGD modeling...")
    
    # Select feature columns for LGD modeling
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
    y = df['lgd']
    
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
    
    print(f"Prepared {X_encoded.shape[1]} features for LGD modeling")
    return X_encoded, y

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate regression model performance with all required metrics
    """
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAE
    mae = mean_absolute_error(y_true, y_pred)
    
    # R²
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    
    return {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

def plot_actual_vs_predicted(results):
    """
    Plot actual vs predicted values for the best model
    """
    # Find the best model based on R²
    best_result = max(results, key=lambda x: x['r2'])
    
    plt.figure(figsize=(10, 8))
    plt.scatter(best_result['y_test'], best_result['y_pred'], alpha=0.5)
    plt.plot([0, 1], [0, 1], 'r--', lw=2)
    plt.xlabel('Actual LGD')
    plt.ylabel('Predicted LGD')
    plt.title(f'Actual vs Predicted LGD - {best_result["model"]}')
    plt.grid(True)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('lgd_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.close()

def train_linear_regression(X_train, X_test, y_train, y_test):
    """
    Train Linear Regression model
    """
    print("\n1. Training Linear Regression...")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    
    # Ensure predictions are within [0, 1] range
    y_pred = np.clip(y_pred, 0, 1)
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred, "Linear Regression")
    
    return model, metrics, y_test, y_pred

def train_random_forest(X_train, X_test, y_train, y_test):
    """
    Train Random Forest Regressor model
    """
    print("\n2. Training Random Forest Regressor...")
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Ensure predictions are within [0, 1] range
    y_pred = np.clip(y_pred, 0, 1)
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred, "Random Forest Regressor")
    
    return model, metrics, y_test, y_pred

def train_gradient_boosting(X_train, X_test, y_train, y_test):
    """
    Train Gradient Boosting Regressor model
    """
    print("\n3. Training Gradient Boosting Regressor...")
    
    # Train model
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Ensure predictions are within [0, 1] range
    y_pred = np.clip(y_pred, 0, 1)
    
    # Evaluate
    metrics = evaluate_model(y_test, y_pred, "Gradient Boosting Regressor")
    
    return model, metrics, y_test, y_pred

def compare_models(results):
    """
    Compare all models and identify the best performer
    """
    print("\n" + "="*60)
    print("LGD MODEL COMPARISON")
    print("="*60)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame(results)
    if not comparison_df.empty:
        comparison_df = comparison_df[['model', 'rmse', 'mae', 'r2']]
        
        # Sort by R² (higher is better)
        comparison_df = comparison_df.sort_values('r2', ascending=False)
        
        print(comparison_df.to_string(index=False))
        
        # Identify best model
        best_model = comparison_df.iloc[0]
        print(f"\nBest Model: {best_model['model']} (R²: {best_model['r2']:.4f})")
    
    print("="*60)

def main():
    """
    Main function to execute the LGD modeling pipeline
    """
    print("Loss Given Default (LGD) Modeling")
    print("=" * 50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    if df is None:
        return
    
    # Define LGD target
    df = define_lgd_target(df)
    
    # Prepare features for modeling
    X, y = prepare_features_for_modeling(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train):,} samples")
    print(f"Test set size: {len(X_test):,} samples")
    print(f"LGD range in training set: {y_train.min():.2%} - {y_train.max():.2%}")
    print(f"LGD range in test set: {y_test.min():.2%} - {y_test.max():.2%}")
    
    # Train and evaluate models
    results = []
    
    # 1. Linear Regression
    lr_model, lr_metrics, lr_y_test, lr_y_pred = train_linear_regression(X_train, X_test, y_train, y_test)
    results.append({**lr_metrics, 'y_test': lr_y_test, 'y_pred': lr_y_pred})
    
    # 2. Random Forest Regressor
    rf_model, rf_metrics, rf_y_test, rf_y_pred = train_random_forest(X_train, X_test, y_train, y_test)
    results.append({**rf_metrics, 'y_test': rf_y_test, 'y_pred': rf_y_pred})
    
    # 3. Gradient Boosting Regressor
    gb_model, gb_metrics, gb_y_test, gb_y_pred = train_gradient_boosting(X_train, X_test, y_train, y_test)
    results.append({**gb_metrics, 'y_test': gb_y_test, 'y_pred': gb_y_pred})
    
    # Compare models
    compare_models(results)
    
    # Plot actual vs predicted for best model
    plot_actual_vs_predicted(results)
    
    print("\n" + "="*50)
    print("LGD Modeling completed successfully!")
    print("="*50)
    print("\nOutput files created:")
    print("- lgd_actual_vs_predicted.png - Actual vs predicted values")
    print("\nNext steps:")
    print("1. Perform hyperparameter tuning for top models")
    print("2. Implement cross-validation")
    print("3. Add model interpretability (SHAP values)")
    print("4. Implement model monitoring and validation")
    print("5. Create regulatory reporting")

if __name__ == "__main__":
    main()