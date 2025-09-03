"""
Script to examine the engineered features
"""

import pandas as pd
import numpy as np

def main():
    # Load the engineered features
    file_path = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\credit_risk_features.parquet"
    
    try:
        df = pd.read_parquet(file_path)
        print("Feature Engineering Summary")
        print("=" * 50)
        print(f"Dataset shape: {df.shape}")
        print(f"Number of rows: {len(df):,}")
        print(f"Number of columns: {len(df.columns)}")
        print("\nColumn names:")
        for i, col in enumerate(df.columns, 1):
            print(f"{i:2d}. {col}")
        
        print("\n" + "=" * 50)
        print("Sample of the data:")
        print("=" * 50)
        print(df.head())
        
        print("\n" + "=" * 50)
        print("Data types:")
        print("=" * 50)
        print(df.dtypes)
        
        print("\n" + "=" * 50)
        print("Statistical summary of numerical features:")
        print("=" * 50)
        print(df.describe())
        
        # Show some of the engineered features
        print("\n" + "=" * 50)
        print("Engineered feature examples:")
        print("=" * 50)
        
        # Credit score bins
        if 'Credit_Score_Bin' in df.columns:
            print("\nCredit Score Bins:")
            print(df['Credit_Score_Bin'].value_counts(dropna=False))
        
        # DTI buckets
        if 'DTI_Bucket' in df.columns:
            print("\nDTI Buckets:")
            print(df['DTI_Bucket'].value_counts(dropna=False))
        
        # LTV categories
        if 'LTV_Category' in df.columns:
            print("\nLTV Categories:")
            print(df['LTV_Category'].value_counts(dropna=False))
        
        # Time features
        if 'Season' in df.columns:
            print("\nSeasonal Distribution:")
            print(df['Season'].value_counts(dropna=False))
            
        if 'Year' in df.columns:
            print("\nYear Distribution:")
            print(df['Year'].value_counts(dropna=False))
        
        print("\n" + "=" * 50)
        print("Feature engineering process completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error loading or examining features: {e}")

if __name__ == "__main__":
    main()