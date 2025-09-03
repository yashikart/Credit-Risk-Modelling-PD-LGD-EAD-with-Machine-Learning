"""
Data Preprocessing Script for Credit Risk Modelling (PD, LGD & EAD)
Merges 2023 Q1-Q4 + 2024 Q1-Q4 datasets into a consolidated dataset.

Author: Credit Risk Team
Date: 2025
"""

import os
import pandas as pd
import dask.dataframe as dd
import numpy as np
from dask.distributed import Client
import warnings
warnings.filterwarnings('ignore')

# Essential columns to keep (based on requirements)
ESSENTIAL_COLUMNS = [
    'Loan_ID',           # Unique identifier for each loan
    'Origination_Date',  # When the loan was originated
    'Balance',           # Current loan balance
    'Interest_Rate',     # Loan interest rate
    'Credit_Score',      # Borrower's credit score
    'LTV',               # Loan-to-Value ratio
    'DTI',               # Debt-to-Income ratio
    'Delinquency_Status', # Loan delinquency status
    'Property_Type'      # Type of property securing the loan
]

def setup_dask_client():
    """
    Setup Dask client for distributed computing
    """
    try:
        client = Client(processes=False, threads_per_worker=2, n_workers=2, memory_limit='2GB')
        print("Dask client initialized successfully")
        return client
    except Exception as e:
        print(f"Failed to initialize Dask client: {e}")
        return None

def parse_quarterly_file(file_path, quarter_name):
    """
    Parse a quarterly CSV file and extract essential columns
    
    Args:
        file_path (str): Path to the quarterly CSV file
        quarter_name (str): Name of the quarter (e.g., '2023Q1')
        
    Returns:
        dask.dataframe: Parsed dataframe with essential columns
    """
    print(f"Parsing {quarter_name} data...")
    
    try:
        # Read the pipe-delimited file with a placeholder for column names
        # We'll read it without headers first and then assign column names
        df = dd.read_csv(
            file_path, 
            sep='|', 
            header=None,
            dtype=str,
            blocksize='64MB',  # Adjust blocksize based on memory constraints
            # Skip the first and last empty columns that come from leading/trailing |
            usecols=range(1, 45)  # Adjust based on actual number of columns
        )
        
        # Filter out empty rows
        df = df.dropna(how='all')
        
        # Add quarter identifier
        df['Quarter'] = quarter_name
        
        # Assign meaningful column names based on position
        # This is a simplified mapping - you'll need to adjust based on actual data structure
        column_mapping = {
            0: 'Loan_ID',
            1: 'Origination_Date',
            3: 'Property_Type',
            6: 'Interest_Rate',
            8: 'Balance',
            9: 'Credit_Score',
            10: 'LTV',
            11: 'DTI'
        }
        
        # Rename columns that exist
        rename_dict = {k: v for k, v in column_mapping.items() if k < len(df.columns)}
        df = df.rename(columns=rename_dict)
        
        # Add placeholder for Delinquency Status
        df['Delinquency_Status'] = 'Unknown'
        
        # Select only essential columns that exist in the dataframe
        available_columns = [col for col in ESSENTIAL_COLUMNS if col in df.columns]
        available_columns.append('Quarter')
        
        if available_columns:
            df = df[available_columns]
            print(f"Successfully parsed {quarter_name} with approximately {len(df)} rows")
            return df
        else:
            print(f"No essential columns found in {quarter_name}")
            return None
        
    except Exception as e:
        print(f"Error parsing {quarter_name}: {e}")
        return None

def merge_quarterly_datasets(data_dir):
    """
    Merge all quarterly datasets from 2023 Q1-Q4 and 2024 Q1-Q4
    
    Args:
        data_dir (str): Path to the data directory containing quarterly folders
        
    Returns:
        dask.dataframe: Merged dataframe with all quarterly data
    """
    print("Starting to merge quarterly datasets...")
    
    # Define the quarters we want to process
    quarters = [
        '2023Q1', '2023Q2', '2023Q3', '2023Q4',
        '2024Q1', '2024Q2', '2024Q3', '2024Q4'
    ]
    
    dataframes = []
    
    for quarter in quarters:
        quarter_path = os.path.join(data_dir, quarter)
        if os.path.exists(quarter_path):
            # Find the CSV file in the quarter directory
            csv_files = [f for f in os.listdir(quarter_path) if f.endswith('.csv')]
            if csv_files:
                file_path = os.path.join(quarter_path, csv_files[0])
                df = parse_quarterly_file(file_path, quarter)
                if df is not None:
                    dataframes.append(df)
            else:
                print(f"No CSV file found in {quarter_path}")
        else:
            print(f"Directory {quarter_path} does not exist")
    
    if not dataframes:
        print("No dataframes to merge")
        return None
    
    # Concatenate all dataframes
    try:
        merged_df = dd.concat(dataframes, ignore_index=True)
        print(f"Successfully merged {len(dataframes)} quarterly datasets")
        return merged_df
    except Exception as e:
        print(f"Error merging datasets: {e}")
        return None

def handle_missing_values(df):
    """
    Handle missing values in the dataset
    
    Args:
        df (dask.dataframe): Input dataframe
        
    Returns:
        dask.dataframe: Dataframe with missing values handled
    """
    print("Handling missing values...")
    
    # For numerical columns, convert to appropriate types and fill with median
    numerical_columns = ['Balance', 'Interest_Rate', 'Credit_Score', 'LTV', 'DTI']
    for col in numerical_columns:
        if col in df.columns:
            # Convert to numeric, coercing errors to NaN
            df[col] = dd.to_numeric(df[col], errors='coerce')
            # Fill with mean instead of median for performance
            mean_val = df[col].mean()
            df[col] = df[col].fillna(mean_val)
    
    # For categorical columns, fill with mode or 'Unknown'
    categorical_columns = ['Property_Type', 'Delinquency_Status']
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # For Loan ID and Origination Date, drop rows with missing values
    critical_columns = ['Loan_ID', 'Origination_Date']
    for col in critical_columns:
        if col in df.columns:
            df = df.dropna(subset=[col])
    
    print("Missing values handled")
    return df

def handle_outliers(df):
    """
    Handle outliers in numerical columns
    
    Args:
        df (dask.dataframe): Input dataframe
        
    Returns:
        dask.dataframe: Dataframe with outliers handled
    """
    print("Handling outliers...")
    
    # Define reasonable ranges for numerical columns
    # These would need to be adjusted based on domain knowledge
    column_ranges = {
        'Credit_Score': (300, 850),
        'LTV': (0, 150),  # LTV can be > 100% in some cases
        'DTI': (0, 100),  # DTI as percentage
        'Interest_Rate': (0, 30),  # Interest rate as percentage
        'Balance': (0, 10000000)  # Reasonable upper limit for loan balance
    }
    
    for col, (min_val, max_val) in column_ranges.items():
        if col in df.columns:
            # Convert to numeric first
            df[col] = dd.to_numeric(df[col], errors='coerce')
            # Cap values at reasonable limits
            df[col] = df[col].clip(lower=min_val, upper=max_val)
    
    print("Outliers handled")
    return df

def encode_categorical_variables(df):
    """
    Encode categorical variables
    
    Args:
        df (dask.dataframe): Input dataframe
        
    Returns:
        dask.dataframe: Dataframe with categorical variables encoded
    """
    print("Encoding categorical variables...")
    
    # For Property Type, we can use label encoding
    if 'Property_Type' in df.columns:
        # Convert to categorical first and make categories known
        df['Property_Type'] = df['Property_Type'].astype('category')
        # Use map_partitions to apply encoding within each partition
        def encode_property_type(partition):
            if not partition.empty:
                partition['Property_Type_Encoded'] = partition['Property_Type'].cat.codes
            return partition
        df = df.map_partitions(encode_property_type, meta=df._meta.assign(Property_Type_Encoded='f8'))
    
    # For Delinquency Status, similar approach
    if 'Delinquency_Status' in df.columns:
        # Convert to categorical first and make categories known
        df['Delinquency_Status'] = df['Delinquency_Status'].astype('category')
        # Use map_partitions to apply encoding within each partition
        def encode_delinquency_status(partition):
            if not partition.empty:
                partition['Delinquency_Status_Encoded'] = partition['Delinquency_Status'].cat.codes
            return partition
        df = df.map_partitions(encode_delinquency_status, meta=df._meta.assign(Delinquency_Status_Encoded='f8'))
    
    print("Categorical variables encoded")
    return df

def sample_data(df, sample_size=10000):
    """
    Sample a subset of the data for modeling
    
    Args:
        df (dask.dataframe): Input dataframe
        sample_size (int): Number of loans to sample
        
    Returns:
        dask.dataframe: Sampled dataframe
    """
    print(f"Sampling {sample_size} loans...")
    
    # Get total number of rows (approximate)
    total_rows = len(df)
    print(f"Total rows in dataset: {total_rows}")
    
    if total_rows > sample_size:
        # Sample a fraction of the data
        fraction = sample_size / total_rows
        sampled_df = df.sample(frac=fraction, random_state=42)
        print(f"Sampled approximately {len(sampled_df)} loans")
        return sampled_df
    else:
        print("Dataset smaller than sample size, returning full dataset")
        return df

def save_to_parquet(df, output_path):
    """
    Save dataframe to Parquet format
    
    Args:
        df (dask.dataframe): Dataframe to save
        output_path (str): Path to save the Parquet file
    """
    print(f"Saving data to {output_path}...")
    
    try:
        # Save to Parquet format for efficient storage and loading
        df.to_parquet(output_path, compression='snappy')
        print("Data successfully saved to Parquet format")
    except Exception as e:
        print(f"Error saving to Parquet: {e}")

def main():
    """
    Main function to execute the full data preprocessing pipeline
    """
    # Setup
    data_dir = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning\\data"
    output_dir = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning"
    
    # Initialize Dask client
    client = setup_dask_client()
    
    # Step 1: Merge quarterly datasets
    merged_df = merge_quarterly_datasets(data_dir)
    
    if merged_df is None:
        print("Failed to merge datasets. Exiting.")
        return
    
    # Step 2: Sample data first to manage memory (10,000 loans as requested)
    print("Sampling 10,000 loans to manage memory constraints...")
    sampled_df = sample_data(merged_df, 10000)
    
    # Step 3: Handle missing values
    sampled_df = handle_missing_values(sampled_df)
    
    # Step 4: Handle outliers
    sampled_df = handle_outliers(sampled_df)
    
    # Step 5: Encode categorical variables
    sampled_df = encode_categorical_variables(sampled_df)
    
    # Step 6: Save to Parquet
    output_path = os.path.join(output_dir, "processed_credit_risk_data.parquet")
    save_to_parquet(sampled_df, output_path)
    
    # Compute and persist the final result
    print("Computing final result...")
    try:
        result = sampled_df.compute()
        print(f"Final dataset shape: {result.shape}")
        print("Data preprocessing completed successfully!")
    except Exception as e:
        print(f"Error computing final result: {e}")
    
    # Cleanup
    if client:
        client.close()

if __name__ == "__main__":
    main()