# Ecommerce Dataset EDA

This project provides a comprehensive Exploratory Data Analysis (EDA) for ecommerce datasets using Python.
Dataset: ecommerce_dataset.csv

## Features

- **Descriptive Statistics**: Mean, median, mode, standard deviation, skewness, and kurtosis
- **Data Visualization**: Histograms, box plots, scatter plots, correlation heatmaps
- **Regression Analysis**: Linear regression and Random Forest regression with feature importance
- **Outlier Detection**: IQR-based outlier analysis with visualizations
- **Categorical Analysis**: Analysis of categorical variables like waterfront, view, condition, grade
- **Missing Value Analysis**: Comprehensive missing data assessment
- **Correlation Analysis**: Feature correlation matrix and highly correlated variable identification

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from real_estate_eda import EcommerceEDA

# Load your ecommerce dataset
eda = EcommerceEDA(data_path='ecommerce_dataset.csv')

# Run complete EDA analysis
results = eda.run_complete_eda()
```

### Advanced Usage

```python
# Load data into a DataFrame first
import pandas as pd
df = pd.read_csv('ecommerce_dataset.csv')

# Initialize EDA with DataFrame
eda = EcommerceEDA(df=df)

# Run individual analysis methods
eda.basic_info()
eda.descriptive_statistics()
eda.correlation_analysis()
eda.regression_analysis()
eda.create_visualizations()
```

## Dataset Requirements

The EDA script expects an ecommerce dataset (ecommerce_dataset.csv) with the following columns:
- `id`: Unique identifier
- `date`: Date of sale
- `price`: Product price (target variable)
- `bedrooms`: Number of bedrooms
- `bathrooms`: Number of bathrooms
- `sqft_living`: Living area in square feet
- `sqft_lot`: Lot size in square feet
- `floors`: Number of floors
- `waterfront`: Waterfront indicator (0/1)
- `view`: View quality rating
- `condition`: Product condition rating
- `grade`: Product grade
- `sqft_above`: Square feet above ground
- `sqft_basement`: Basement square feet
- `yr_built`: Year built
- `yr_renovated`: Year renovated
- `zipcode`: Postal code
- `lat`: Latitude
- `long`: Longitude
- `sqft_living15`: Average living area of 15 nearest neighbors
- `sqft_lot15`: Average lot area of 15 nearest neighbors

## Output

The EDA script provides:

1. **Statistical Summary**: Comprehensive descriptive statistics
2. **Visualizations**: Multiple plots showing data distributions and relationships
3. **Regression Models**: Linear and Random Forest regression with performance metrics
4. **Feature Importance**: Ranking of features by importance for ecommerce data
5. **Outlier Analysis**: Identification and visualization of outliers
6. **Correlation Analysis**: Feature correlation matrix and highly correlated pairs

## Example Output

The script will generate:
- Console output with statistical summaries
- Multiple matplotlib/seaborn visualizations
- Regression model performance metrics for ecommerce data
- Feature importance rankings
- Outlier detection results

## Customization

You can customize the analysis by:
- Modifying the feature selection in `regression_analysis()`
- Adjusting visualization parameters in `create_visualizations()`
- Changing outlier detection thresholds in `outlier_analysis()`
- Adding new analysis methods to the `EcommerceEDA` class

## Dependencies

- pandas: Data manipulation and analysis
- numpy: Numerical computing
- matplotlib: Basic plotting
- seaborn: Statistical data visualization
- scipy: Scientific computing
- scikit-learn: Machine learning algorithms
- jupyter: Interactive development (optional)
