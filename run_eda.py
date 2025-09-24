"""
Script to run Ecommerce EDA analysis
This script demonstrates how to load and analyze the ecommerce dataset
"""

import pandas as pd
import numpy as np
from real_estate_eda import EcommerceEDA

def create_sample_ecommerce_data():
    """Create a sample ecommerce dataset for demonstration"""
    print("Creating sample ecommerce dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'id': range(1, n_samples + 1),
        'date': pd.date_range('2020-01-01', periods=n_samples, freq='D').strftime('%Y%m%dT%H%M%S'),
        'price': np.random.lognormal(8, 1, n_samples),  # Ecommerce prices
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
        'yr_renovated': np.random.choice([0] + list(range(1990, 2020)), n_samples, p=[0.7] + [0.3/30]*30),
        'zipcode': np.random.randint(98001, 98199, n_samples),
        'lat': np.random.normal(47.6, 0.1, n_samples),
        'long': np.random.normal(-122.3, 0.1, n_samples),
        'sqft_living15': np.random.normal(2000, 300, n_samples).astype(int),
        'sqft_lot15': np.random.normal(8000, 1500, n_samples).astype(int)
    }
    
    df = pd.DataFrame(data)
    return df

def main():
    """Main function to run EDA analysis"""
    print("="*60)
    print("ECOMMERCE DATASET EDA ANALYSIS")
    print("="*60)
    
    # Try to load the actual CSV file first
    try:
        print("Attempting to load ecommerce_dataset.csv...")
        df = pd.read_csv('ecommerce_dataset.csv')
        print(f"✅ Successfully loaded ecommerce_dataset.csv")
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Initialize EDA with the loaded data
        eda = EcommerceEDA(df=df)
        
    except FileNotFoundError:
        print("❌ ecommerce_dataset.csv not found!")
        print("Creating sample dataset for demonstration...")
        
        # Create sample data
        df = create_sample_ecommerce_data()
        
        # Save sample data to CSV
        df.to_csv('ecommerce_dataset.csv', index=False)
        print("✅ Sample dataset saved as ecommerce_dataset.csv")
        
        # Initialize EDA with sample data
        eda = EcommerceEDA(df=df)
    
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Display basic information about the dataset
    print("\n" + "="*50)
    print("DATASET OVERVIEW")
    print("="*50)
    print(f"Dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"Data types:")
    print(df.dtypes)
    
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    print(f"\nBasic statistics:")
    print(df.describe())
    
    # Ask user if they want to run full EDA
    print("\n" + "="*50)
    print("EDA ANALYSIS OPTIONS")
    print("="*50)
    print("1. Run complete EDA analysis (recommended)")
    print("2. Run individual analysis methods")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == '1':
        print("\n🚀 Running complete EDA analysis...")
        results = eda.run_complete_eda()
        print("\n✅ EDA analysis completed successfully!")
        
    elif choice == '2':
        print("\n🔍 Running individual analysis methods...")
        
        print("\n1. Basic Information:")
        eda.basic_info()
        
        print("\n2. Missing Values Analysis:")
        eda.missing_values_analysis()
        
        print("\n3. Descriptive Statistics:")
        eda.descriptive_statistics()
        
        print("\n4. Categorical Analysis:")
        eda.categorical_analysis()
        
        print("\n5. Correlation Analysis:")
        eda.correlation_analysis()
        
        print("\n6. Creating Visualizations:")
        eda.create_visualizations()
        
        print("\n7. Regression Analysis:")
        eda.regression_analysis()
        
        print("\n8. Outlier Analysis:")
        eda.outlier_analysis()
        
        print("\n✅ Individual analysis completed!")
        
    elif choice == '3':
        print("👋 Goodbye!")
        return
        
    else:
        print("❌ Invalid choice. Please run the script again.")

if __name__ == "__main__":
    main()
