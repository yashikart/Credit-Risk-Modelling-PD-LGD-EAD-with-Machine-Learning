"""
Project overview script that summarizes all files and their purposes
"""

import os

def main():
    project_dir = "c:\\Users\\Yashika\\Credit Risk Modelling PD, LGD & EAD with Machine Learning"
    
    print("Credit Risk Modelling Project - File Overview")
    print("=" * 60)
    
    # List all files in the project directory
    files = os.listdir(project_dir)
    
    # Categorize files by type
    python_scripts = []
    data_files = []
    documentation = []
    others = []
    
    for file in files:
        file_path = os.path.join(project_dir, file)
        if os.path.isfile(file_path):
            if file.endswith('.py'):
                python_scripts.append(file)
            elif file.endswith('.md'):
                documentation.append(file)
            elif file.endswith('.txt'):
                others.append(file)
            elif file.endswith('.parquet'):
                data_files.append(file)
        elif os.path.isdir(file_path):
            if file == "data":
                # This is the main data directory
                pass
            else:
                # This is an output directory
                data_files.append(file + "/")
    
    print("\nPYTHON SCRIPTS:")
    print("-" * 20)
    scripts_info = {
        "full_data_preprocessing.py": "Merges quarterly datasets and handles data preprocessing",
        "feature_engineering.py": "Creates borrower, loan, behavioral, and time-based features",
        "modeling_example.py": "Demonstrates PD model development with example algorithms",
        "examine_features.py": "Examines and summarizes the engineered features",
        "project_overview.py": "This script - provides project file overview",
        "pd_modeling.py": "Implements comprehensive PD modeling with multiple algorithms"
    }
    
    for script in sorted(python_scripts):
        description = scripts_info.get(script, "Python script")
        print(f"  {script:<30} - {description}")
    
    print("\nDATA FILES:")
    print("-" * 20)
    data_info = {
        "credit_risk_features.parquet": "Engineered features dataset (407KB, 9,996 loans)",
        "processed_credit_risk_data.parquet/": "Directory for preprocessed data output",
        "data/": "Main directory containing raw quarterly datasets"
    }
    
    # Add all data files
    for data_file in sorted(data_files):
        description = data_info.get(data_file, "Data file or directory")
        print(f"  {data_file:<30} - {description}")
    
    print("\nDOCUMENTATION:")
    print("-" * 20)
    doc_info = {
        "README.md": "Data preprocessing documentation",
        "FEATURES_README.md": "Feature engineering documentation",
        "PROJECT_SUMMARY.md": "Overall project overview",
        "COMPLETION_SUMMARY.md": "Project completion summary",
        "PD_MODELING_README.md": "PD modeling documentation",
        "PD_COMPLETION_SUMMARY.md": "PD modeling completion summary"
    }
    
    for doc in sorted(documentation):
        description = doc_info.get(doc, "Documentation file")
        print(f"  {doc:<30} - {description}")
    
    print("\nCONFIGURATION:")
    print("-" * 20)
    config_info = {
        "requirements.txt": "Python package dependencies"
    }
    
    for config in sorted(others):
        description = config_info.get(config, "Configuration file")
        print(f"  {config:<30} - {description}")
    
    print("\n" + "=" * 60)
    print("PROJECT STATUS: COMPLETED")
    print("=" * 60)
    print("\nTo run the complete workflow:")
    print("1. python full_data_preprocessing.py")
    print("2. python feature_engineering.py") 
    print("3. python modeling_example.py")
    print("\nTo examine the results:")
    print("   python examine_features.py")
    print("   python project_overview.py")

if __name__ == "__main__":
    main()