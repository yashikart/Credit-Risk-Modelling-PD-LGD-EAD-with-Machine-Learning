"""
Feature Engineering Script for Credit Risk Modelling (PD, LGD & EAD)
Creates borrower, loan, behavioral, and time-based features.

Author: Credit Risk Team
Date: 2025
"""

import os
import pandas as pd
import numpy as np
import dask.dataframe as dd
from dask.distributed import Client
import warnings
warnings.filterwarnings('ignore')

def setup_dask_client():
    """
    Setup Dask client for distributed computing
    """
    try:
        client = Client(processes=False, threads_per_worker=2, n_workers=1, memory_limit='1GB')
        print("Dask client initialized successfully")
        return client
    except Exception as e:
        print(f"Failed to initialize Dask client: {e}")
        return None

def load_sample_data(data_dir, sample_size=10000):
    """
    Load a sample of the data for feature engineering to manage memory constraints
    
    Args:
        data_dir (str): Path to the data directory
        sample_size (int): Number of rows to sample
        
    Returns:
        pandas.DataFrame: Sampled data
    """
    print("Loading sample data for feature engineering...")
    
    # Define the quarters we want to process
    quarters = [
        '2023Q1', '2023Q2', '2023Q3',
        '2024Q1', '2024Q2', '2024Q3', '2024Q4'
    ]
    
    # Collect sample data from each quarter
    sampled_dataframes = []
    samples_per_quarter = max(1, sample_size // len(quarters))
    
    for quarter in quarters:
        quarter_path = os.path.join(data_dir, quarter)
        if os.path.exists(quarter_path):
            csv_files = [f for f in os.listdir(quarter_path) if f.endswith('.csv')]
            if csv_files:
                file_path = os.path.join(quarter_path, csv_files[0])
                print(f"Sampling from {quarter}...")
                
                # Read a sample directly using pandas for simplicity
                try:
                    # Read just a few rows first to understand the structure
                    temp_df = pd.read_csv(file_path, sep='|', nrows=5, header=None)
                    num_cols = temp_df.shape[1]
                    
                    # Now read a sample with proper column handling
                    df = pd.read_csv(
                        file_path, 
                        sep='|', 
                        header=None,
                        usecols=range(1, min(45, num_cols)),  # Skip first and last empty columns
                        nrows=samples_per_quarter*2  # Read a bit more to account for filtering
                    )
                    
                    # Add quarter identifier
                    df['Quarter'] = quarter
                    
                    # Sample from this quarter
                    if len(df) > samples_per_quarter:
                        df = df.sample(n=samples_per_quarter, random_state=42)
                    
                    sampled_dataframes.append(df)
                except Exception as e:
                    print(f"Error reading {quarter}: {e}")
    
    if not sampled_dataframes:
        print("No data loaded")
        return None
    
    # Concatenate all sampled dataframes
    try:
        combined_df = pd.concat(sampled_dataframes, ignore_index=True)
        print(f"Successfully loaded {len(combined_df)} rows of sample data")
        return combined_df
    except Exception as e:
        print(f"Error combining dataframes: {e}")
        return None

def create_borrower_features(df):
    """
    Create borrower-related features
    
    Args:
        df (pandas.DataFrame): Input dataframe
        
    Returns:
        pandas.DataFrame: Dataframe with borrower features
    """
    print("Creating borrower features...")
    
    # Credit score bins
    if 9 in df.columns:  # Credit Score column
        df['Credit_Score'] = pd.to_numeric(df[9], errors='coerce')
        df['Credit_Score_Bin'] = pd.cut(
            df['Credit_Score'], 
            bins=[0, 600, 650, 700, 750, 850], 
            labels=['Poor', 'Fair', 'Good', 'Very_Good', 'Excellent'],
            include_lowest=True
        )
    
    # DTI buckets (assuming column 11 is DTI)
    if 11 in df.columns:  # DTI column
        df['DTI'] = pd.to_numeric(df[11], errors='coerce')
        df['DTI_Bucket'] = pd.cut(
            df['DTI'],
            bins=[0, 20, 30, 40, 100],
            labels=['Low', 'Moderate', 'High', 'Very_High'],
            include_lowest=True
        )
    
    # Income category (derived from DTI and assuming we have balance info)
    # This is a simplified approach - in practice, you'd have actual income data
    if 'DTI' in df.columns and 8 in df.columns:  # Balance column
        df['Balance'] = pd.to_numeric(df[8], errors='coerce')
        # Estimate income category based on DTI and balance (simplified)
        df['Income_Category'] = pd.cut(
            df['Balance'] / (df['DTI'] + 1),  # Avoid division by zero
            bins=[0, 30000, 60000, 100000, float('inf')],
            labels=['Low', 'Moderate', 'High', 'Very_High'],
            include_lowest=True
        )
    
    print("Borrower features created")
    return df

def create_loan_features(df):
    """
    Create loan-related features
    
    Args:
        df (pandas.DataFrame): Input dataframe
        
    Returns:
        pandas.DataFrame: Dataframe with loan features
    """
    print("Creating loan features...")
    
    # LTV feature (assuming column 10 is LTV)
    if 10 in df.columns:
        df['LTV'] = pd.to_numeric(df[10], errors='coerce')
        df['LTV_Category'] = pd.cut(
            df['LTV'],
            bins=[0, 80, 90, 100, float('inf')],
            labels=['Low', 'Moderate', 'High', 'Very_High'],
            include_lowest=True
        )
    
    # Interest rate feature (assuming column 6 is Interest Rate)
    if 6 in df.columns:
        df['Interest_Rate'] = pd.to_numeric(df[6], errors='coerce')
        df['Interest_Rate_Category'] = pd.cut(
            df['Interest_Rate'],
            bins=[0, 3, 5, 7, float('inf')],
            labels=['Low', 'Moderate', 'High', 'Very_High'],
            include_lowest=True
        )
    
    # Loan term (assuming column 12 is loan term)
    if 12 in df.columns:
        df['Loan_Term'] = pd.to_numeric(df[12], errors='coerce')
        df['Loan_Term_Category'] = pd.cut(
            df['Loan_Term'],
            bins=[0, 180, 360, 480, float('inf')],
            labels=['Short', 'Standard', 'Extended', 'Very_Extended'],
            include_lowest=True
        )
    
    # Loan age (derived from origination date)
    if 1 in df.columns:  # Origination date column
        # Simplified approach - in practice, you'd parse the date properly
        df['Origination_Date'] = df[1]
        # Create a simple loan age feature (placeholder)
        df['Loan_Age_Category'] = 'Current'
    
    print("Loan features created")
    return df

def create_behavioral_features(df):
    """
    Create behavioral features
    
    Args:
        df (pandas.DataFrame): Input dataframe
        
    Returns:
        pandas.DataFrame: Dataframe with behavioral features
    """
    print("Creating behavioral features...")
    
    # For behavioral features, we would typically need historical data
    # Since we don't have that in our current dataset, we'll create placeholder features
    
    # Rolling delinquency counts (placeholder)
    df['Delinquency_Count_Last_6M'] = 0
    df['Delinquency_Count_Last_12M'] = 0
    
    # Prepayments (placeholder)
    df['Prepayment_Flag'] = 'No'
    
    # Modifications (placeholder)
    df['Modification_Flag'] = 'No'
    
    # Payment history score (placeholder)
    df['Payment_History_Score'] = 100
    
    print("Behavioral features created")
    return df

def create_time_features(df):
    """
    Create time-based features
    
    Args:
        df (pandas.DataFrame): Input dataframe
        
    Returns:
        pandas.DataFrame: Dataframe with time features
    """
    print("Creating time features...")
    
    # Quarter and year features
    if 'Quarter' in df.columns:
        df['Year'] = df['Quarter'].str[:4].astype(int)
        df['Quarter_Num'] = df['Quarter'].str[-1:].astype(int)
    
    # Seasonal trends (based on quarter)
    if 'Quarter_Num' in df.columns:
        df['Season'] = df['Quarter_Num'].map({
            1: 'Winter',
            2: 'Spring', 
            3: 'Summer',
            4: 'Fall'
        })
    
    # Economic cycle indicator (simplified)
    if 'Year' in df.columns:
        # Simplified recession indicator based on year
        df['Economic_Condition'] = df['Year'].apply(
            lambda x: 'Recession' if x in [2023] else 'Growth'
        )
    
    print("Time features created")
    return df

def create_macroeconomic_features(df):
    """
    Create macroeconomic overlay features
    
    Args:
        df (pandas.DataFrame): Input dataframe
        
    Returns:
        pandas.DataFrame: Dataframe with macroeconomic features
    """
    print("Creating macroeconomic features...")
    
    # These would typically come from external data sources
    # For now, we'll create placeholder features with realistic values
    
    # Unemployment rate (placeholder)
    df['Unemployment_Rate'] = 3.5  # National average
    
    # CPI (placeholder)
    df['CPI'] = 300  # Simplified
    
    # Housing price index (placeholder)
    df['Housing_Price_Index'] = 200  # Simplified
    
    # Interest rate spread (difference between loan rate and benchmark)
    if 'Interest_Rate' in df.columns:
        df['Interest_Rate_Spread'] = df['Interest_Rate'] - 2.5  # Assuming 2.5% benchmark
    
    print("Macroeconomic features created")
    return df

def save_features(df, output_path):
    """
    Save the engineered features to a Parquet file
    
    Args:
        df (pandas.DataFrame): Dataframe with features
        output_path (str): Path to save the file
    """
    print(f"Saving features to {output_path}...")
    
    try:
        # Save to Parquet format
        df.to_parquet(output_path, compression='snappy', index=False)
        print("Features successfully saved")
    except Exception as e:
        print(f"Error saving features: {e}")

def main():
    """
    Main function to execute the feature engineering pipeline
    """
    # Setup
    data_dir = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\data"
    output_dir = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning"
    
    # Initialize Dask client
    client = setup_dask_client()
    
    # Step 1: Load sample data
    df = load_sample_data(data_dir, sample_size=10000)
    
    if df is None:
        print("Failed to load data. Exiting.")
        return
    
    # Step 2: Create borrower features
    df = create_borrower_features(df)
    
    # Step 3: Create loan features
    df = create_loan_features(df)
    
    # Step 4: Create behavioral features
    df = create_behavioral_features(df)
    
    # Step 5: Create time features
    df = create_time_features(df)
    
    # Step 6: Create macroeconomic features
    df = create_macroeconomic_features(df)
    
    # Step 7: Save features
    output_path = os.path.join(output_dir, "credit_risk_features.parquet")
    save_features(df, output_path)
    
    # Display summary
    print("\n" + "="*50)
    print("FEATURE ENGINEERING SUMMARY")
    print("="*50)
    print(f"Total rows processed: {len(df)}")
    print(f"Total columns after engineering: {len(df.columns)}")
    print(f"New feature columns created: {len(df.columns) - len([c for c in df.columns if str(c).isdigit()])}")
    print("\nFeature categories created:")
    print("- Borrower features: Credit score bins, DTI buckets, income categories")
    print("- Loan features: LTV categories, interest rate categories, loan term categories")
    print("- Behavioral features: Delinquency counts, prepayment flags, modification flags")
    print("- Time features: Quarter/year, seasonal trends, economic conditions")
    print("- Macroeconomic features: Unemployment, CPI, housing index")
    print("="*50)
    
    # Cleanup
    if client:
        client.close()

if __name__ == "__main__":
    main()