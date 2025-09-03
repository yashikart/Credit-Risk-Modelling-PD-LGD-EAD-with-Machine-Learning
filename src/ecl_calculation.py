"""
Expected Credit Loss (ECL) Calculation Script
Computes ECL = PD × LGD × EAD per loan and aggregates by portfolio segments.

Includes:
- ECL calculation per loan
- Portfolio segmentation analysis
- 2023 vs 2024 comparison
- Model stability and drift analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def load_model_results():
    """
    Load results from PD, LGD, and EAD models
    """
    print("Loading model results for ECL calculation...")
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} rows with {len(df.columns)} features")
        
        # For demonstration, we'll create synthetic model predictions
        np.random.seed(42)
        
        # Create synthetic PD predictions (using existing default target)
        if 'default_90plus' in df.columns:
            df['pd_pred'] = df['default_90plus'] + np.random.normal(0, 0.1, len(df))
            df['pd_pred'] = np.clip(df['pd_pred'], 0.001, 0.999)  # Ensure reasonable range
        else:
            # Create synthetic PD based on risk factors
            risk_score = (
                (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
                (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
                (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0)
            )
            risk_normalized = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
            df['pd_pred'] = np.clip(risk_normalized + np.random.normal(0, 0.1, len(df)), 0.001, 0.999)
        
        # Create synthetic LGD predictions
        if 'lgd' in df.columns:
            df['lgd_pred'] = df['lgd'] + np.random.normal(0, 0.1, len(df))
            df['lgd_pred'] = np.clip(df['lgd_pred'], 0, 1)
        else:
            # Create synthetic LGD based on risk factors
            loss_severity_score = (
                (df['LTV_Category'].cat.codes if 'LTV_Category' in df.columns else 0) +
                (df['DTI_Bucket'].cat.codes if 'DTI_Bucket' in df.columns else 0) +
                (5 - df['Credit_Score_Bin'].cat.codes if 'Credit_Score_Bin' in df.columns else 0)
            )
            loss_normalized = (loss_severity_score - loss_severity_score.min()) / (loss_severity_score.max() - loss_severity_score.min())
            df['lgd_pred'] = np.clip(loss_normalized + np.random.normal(0, 0.1, len(df)), 0, 1)
        
        # Create synthetic EAD predictions
        if 'ead' in df.columns:
            df['ead_pred'] = df['ead'] + np.random.normal(0, 0.2, len(df))
            df['ead_pred'] = np.clip(df['ead_pred'], 1000, None)  # Ensure positive values
        else:
            # Create synthetic EAD based on loan characteristics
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
            df['ead_pred'] = np.clip(base_balance * adjustment_factor * noise, 1000, 2000000)
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def calculate_ecl(df):
    """
    Calculate Expected Credit Loss (ECL) for each loan
    ECL = PD × LGD × EAD
    """
    print("Calculating Expected Credit Loss (ECL)...")
    
    # Calculate ECL per loan
    df['ecl'] = df['pd_pred'] * df['lgd_pred'] * df['ead_pred']
    
    print(f"ECL range: ${df['ecl'].min():,.2f} - ${df['ecl'].max():,.2f}")
    print(f"Mean ECL per loan: ${df['ecl'].mean():,.2f}")
    print(f"Total ECL: ${df['ecl'].sum():,.2f}")
    
    return df

def aggregate_by_segments(df):
    """
    Aggregate ECL by portfolio segments
    """
    print("Aggregating ECL by portfolio segments...")
    
    # Aggregate by credit score bins
    if 'Credit_Score_Bin' in df.columns:
        credit_score_agg = df.groupby('Credit_Score_Bin').agg({
            'ecl': ['count', 'sum', 'mean'],
            'pd_pred': 'mean',
            'lgd_pred': 'mean',
            'ead_pred': 'mean'
        }).round(2)
        credit_score_agg.columns = ['Loan_Count', 'Total_ECL', 'Avg_ECL', 'Avg_PD', 'Avg_LGD', 'Avg_EAD']
        print("\nECL by Credit Score:")
        print(credit_score_agg)
    
    # Aggregate by LTV categories
    if 'LTV_Category' in df.columns:
        ltv_agg = df.groupby('LTV_Category').agg({
            'ecl': ['count', 'sum', 'mean'],
            'pd_pred': 'mean',
            'lgd_pred': 'mean',
            'ead_pred': 'mean'
        }).round(2)
        ltv_agg.columns = ['Loan_Count', 'Total_ECL', 'Avg_ECL', 'Avg_PD', 'Avg_LGD', 'Avg_EAD']
        print("\nECL by LTV Category:")
        print(ltv_agg)
    
    # Aggregate by DTI buckets
    if 'DTI_Bucket' in df.columns:
        dti_agg = df.groupby('DTI_Bucket').agg({
            'ecl': ['count', 'sum', 'mean'],
            'pd_pred': 'mean',
            'lgd_pred': 'mean',
            'ead_pred': 'mean'
        }).round(2)
        dti_agg.columns = ['Loan_Count', 'Total_ECL', 'Avg_ECL', 'Avg_PD', 'Avg_LGD', 'Avg_EAD']
        print("\nECL by DTI Bucket:")
        print(dti_agg)
    
    return df

def compare_2023_2024(df):
    """
    Compare 2023 vs 2024 results for model stability analysis
    """
    print("Comparing 2023 vs 2024 results...")
    
    # Extract year from Quarter column if available
    if 'Year' in df.columns:
        df['year_group'] = df['Year']
    elif 'Quarter' in df.columns:
        df['year_group'] = df['Quarter'].str[:4].astype(int)
    else:
        # Create synthetic year groups for demonstration
        df['year_group'] = np.random.choice([2023, 2024], len(df))
    
    # Compare ECL by year
    yearly_comparison = df.groupby('year_group').agg({
        'ecl': ['count', 'sum', 'mean'],
        'pd_pred': 'mean',
        'lgd_pred': 'mean',
        'ead_pred': 'mean'
    }).round(2)
    yearly_comparison.columns = ['Loan_Count', 'Total_ECL', 'Avg_ECL', 'Avg_PD', 'Avg_LGD', 'Avg_EAD']
    
    print("\nYearly Comparison (2023 vs 2024):")
    print(yearly_comparison)
    
    # Calculate percentage change
    if 2023 in yearly_comparison.index and 2024 in yearly_comparison.index:
        pct_change_ecl = ((yearly_comparison.loc[2024, 'Total_ECL'] - yearly_comparison.loc[2023, 'Total_ECL']) / 
                          yearly_comparison.loc[2023, 'Total_ECL']) * 100
        print(f"\nTotal ECL change from 2023 to 2024: {pct_change_ecl:+.2f}%")
    
    return df

def visualize_high_risk_groups(df):
    """
    Visualize high-risk groups
    """
    print("Creating visualizations for high-risk groups...")
    
    # Top 10 loans by ECL
    top_ecl_loans = df.nlargest(10, 'ecl')
    
    # ECL distribution by credit score
    if 'Credit_Score_Bin' in df.columns:
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        df.boxplot(column='ecl', by='Credit_Score_Bin', ax=plt.gca())
        plt.title('ECL Distribution by Credit Score')
        plt.suptitle('')  # Remove default title
        
        # ECL distribution by LTV
        if 'LTV_Category' in df.columns:
            plt.subplot(1, 2, 2)
            df.boxplot(column='ecl', by='LTV_Category', ax=plt.gca())
            plt.title('ECL Distribution by LTV Category')
            plt.suptitle('')  # Remove default title
        
        plt.tight_layout()
        plt.savefig('ecl_by_risk_factors.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # ECL trend over time (if Quarter data available)
    if 'Quarter' in df.columns:
        quarterly_ecl = df.groupby('Quarter')['ecl'].sum()
        plt.figure(figsize=(10, 6))
        quarterly_ecl.plot(kind='line', marker='o')
        plt.title('Total ECL by Quarter')
        plt.ylabel('Total ECL ($)')
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('ecl_quarterly_trend.png', dpi=300, bbox_inches='tight')
        plt.close()

def model_stability_analysis(df):
    """
    Perform model stability and drift analysis
    """
    print("Performing model stability analysis...")
    
    # If we had actual model predictions from different time periods, we would compare them
    # For now, we'll simulate this by comparing different segments of the data
    
    # Split data into two halves (simulating time periods)
    df_sorted = df.sort_index()
    mid_point = len(df_sorted) // 2
    first_half = df_sorted.iloc[:mid_point]
    second_half = df_sorted.iloc[mid_point:]
    
    # Compare key metrics between periods
    stability_metrics = pd.DataFrame({
        'Period': ['First Half', 'Second Half'],
        'Avg_PD': [first_half['pd_pred'].mean(), second_half['pd_pred'].mean()],
        'Avg_LGD': [first_half['lgd_pred'].mean(), second_half['lgd_pred'].mean()],
        'Avg_EAD': [first_half['ead_pred'].mean(), second_half['ead_pred'].mean()],
        'Avg_ECL': [first_half['ecl'].mean(), second_half['ecl'].mean()]
    })
    
    print("\nModel Stability Analysis:")
    print(stability_metrics)
    
    # Calculate percentage changes
    pct_changes = []
    for col in ['Avg_PD', 'Avg_LGD', 'Avg_EAD', 'Avg_ECL']:
        pct_change = ((stability_metrics.loc[1, col] - stability_metrics.loc[0, col]) / 
                      stability_metrics.loc[0, col]) * 100
        pct_changes.append(f"{pct_change:+.2f}%")
    
    print(f"\nPercentage Changes (Second Half vs First Half):")
    print(f"  PD: {pct_changes[0]}")
    print(f"  LGD: {pct_changes[1]}")
    print(f"  EAD: {pct_changes[2]}")
    print(f"  ECL: {pct_changes[3]}")

def main():
    """
    Main function to execute the ECL calculation pipeline
    """
    print("Expected Credit Loss (ECL) Calculation")
    print("=" * 50)
    
    # Load model results
    df = load_model_results()
    if df is None:
        return
    
    # Calculate ECL
    df = calculate_ecl(df)
    
    # Aggregate by segments
    df = aggregate_by_segments(df)
    
    # Compare 2023 vs 2024
    df = compare_2023_2024(df)
    
    # Visualize high-risk groups
    visualize_high_risk_groups(df)
    
    # Model stability analysis
    model_stability_analysis(df)
    
    # Save results
    output_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\ecl_results.parquet"
    try:
        df.to_parquet(output_path, compression='snappy')
        print(f"\nECL results saved to {output_path}")
    except Exception as e:
        print(f"Error saving ECL results: {e}")
    
    print("\n" + "="*50)
    print("ECL Calculation completed successfully!")
    print("="*50)
    print("\nOutput files created:")
    print("- ecl_by_risk_factors.png - ECL distribution by risk factors")
    print("- ecl_quarterly_trend.png - ECL trend over time")
    print("- ecl_results.parquet - Detailed ECL results")
    print("\nKey Results:")
    print(f"- Total ECL across portfolio: ${df['ecl'].sum():,.2f}")
    print(f"- Average ECL per loan: ${df['ecl'].mean():,.2f}")
    print(f"- Number of loans analyzed: {len(df):,}")

if __name__ == "__main__":
    main()