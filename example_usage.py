"""
Example usage script for Ecommerce EDA
This script demonstrates how to use the EcommerceEDA class with your ecommerce dataset
Dataset: ecommerce_dataset.csv
"""

import pandas as pd
import numpy as np
from real_estate_eda import EcommerceEDA

def create_sample_data():
    """Create a sample ecommerce dataset for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'id': range(1, n_samples + 1),
        'date': pd.date_range('2014-01-01', periods=n_samples, freq='D').strftime('%Y%m%dT%H%M%S'),
        'price': np.random.lognormal(12, 0.5, n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.choice([1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0], n_samples),
        'sqft_living': np.random.normal(2000, 500, n_samples).astype(int),
        'sqft_lot': np.random.normal(8000, 2000, n_samples).astype(int),
        'floors': np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0], n_samples),
        'waterfront': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
        'view': np.random.randint(0, 5, n_samples),
        'condition': np.random.randint(1, 6, n_samples),
        'grade': np.random.randint(1, 14, n_samples),
        'sqft_above': np.random.normal(1500, 400, n_samples).astype(int),
        'sqft_basement': np.random.normal(500, 200, n_samples).astype(int),
        'yr_built': np.random.randint(1900, 2020, n_samples),
        'yr_renovated': np.random.choice([0] + list(range(1990, 2020)), n_samples, p=[0.7] + [0.3/29]*29),
        'zipcode': np.random.randint(98001, 98199, n_samples),
        'lat': np.random.normal(47.6, 0.1, n_samples),
        'long': np.random.normal(-122.3, 0.1, n_samples),
        'sqft_living15': np.random.normal(2000, 300, n_samples).astype(int),
        'sqft_lot15': np.random.normal(8000, 1500, n_samples).astype(int)
    }
    
    return pd.DataFrame(data)

def main():
    """Main function demonstrating EDA usage"""
    print("Ecommerce EDA Example")
    print("=" * 30)
    print("Dataset: ecommerce_dataset.csv")
    
    # Option 1: Load actual ecommerce dataset
    print("Loading ecommerce dataset...")
    try:
        eda = EcommerceEDA(data_path='ecommerce_dataset.csv')
        print("Successfully loaded ecommerce_dataset.csv")
    except FileNotFoundError:
        print("ecommerce_dataset.csv not found. Using sample data for demonstration...")
        sample_df = create_sample_data()
        eda = EcommerceEDA(df=sample_df)
    
    # Run complete EDA analysis
    print("\nRunning complete EDA analysis...")
    results = eda.run_complete_eda()
    
    print("\n" + "=" * 50)
    print("EDA Analysis Summary")
    print("=" * 50)
    
    # Display some key results
    print(f"Dataset shape: {eda.df.shape}")
    print(f"Missing values: {eda.df.isnull().sum().sum()}")
    print(f"Price statistics:")
    print(f"  Mean: ${eda.df['price'].mean():,.2f}")
    print(f"  Median: ${eda.df['price'].median():,.2f}")
    print(f"  Mode: ${eda.df['price'].mode().iloc[0]:,.2f}")
    print(f"  Std Dev: ${eda.df['price'].std():,.2f}")
    
    # Option 2: Load from CSV file (uncomment to use)
    # print("\nLoading from CSV file...")
    # eda_csv = EcommerceEDA(data_path='ecommerce_dataset.csv')
    # results_csv = eda_csv.run_complete_eda()
    
    # Option 3: Run individual analysis methods
    print("\n" + "=" * 50)
    print("Individual Analysis Methods")
    print("=" * 50)
    
    # Basic information
    print("\n1. Basic Dataset Information:")
    eda.basic_info()
    
    # Descriptive statistics
    print("\n2. Descriptive Statistics:")
    stats = eda.descriptive_statistics()
    
    # Correlation analysis
    print("\n3. Correlation Analysis:")
    corr_matrix = eda.correlation_analysis()
    
    # Regression analysis
    print("\n4. Regression Analysis:")
    regression_results = eda.regression_analysis()
    
    print("\n" + "=" * 50)
    print("Example completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main()
