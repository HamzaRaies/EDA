import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class EcommerceEDA:
    def __init__(self, data_path=None, df=None):
        """
        Initialize the EDA class with either a file path or DataFrame
        """
        if df is not None:
            self.df = df.copy()
        elif data_path:
            self.df = pd.read_csv(data_path)
        else:
            raise ValueError("Either data_path or df must be provided")
        
        print("Ecommerce dataset loaded successfully!")
        print(f"Dataset shape: {self.df.shape}")
        print(f"Dataset source: ecommerce_dataset.csv")
        
    def basic_info(self):
        """Display basic information about the dataset"""
        print("\n" + "="*50)
        print("BASIC ECOMMERCE DATASET INFORMATION")
        print("="*50)
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Number of rows: {self.df.shape[0]}")
        print(f"Number of columns: {self.df.shape[1]}")
        
        print("\nColumn names and data types:")
        print(self.df.dtypes)
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nLast 5 rows:")
        print(self.df.tail())
        
        print("\nDataset info:")
        self.df.info()
        
    def missing_values_analysis(self):
        """Analyze missing values in the dataset"""
        print("\n" + "="*50)
        print("MISSING VALUES ANALYSIS - ECOMMERCE DATA")
        print("="*50)
        
        missing_data = self.df.isnull().sum()
        missing_percentage = (missing_data / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percentage
        })
        
        print(missing_df[missing_df['Missing Count'] > 0])
        
        if missing_data.sum() == 0:
            print("No missing values found in the dataset!")
        else:
            print(f"\nTotal missing values: {missing_data.sum()}")
            
        return missing_df
    
    def descriptive_statistics(self):
        """Calculate comprehensive descriptive statistics"""
        print("\n" + "="*50)
        print("DESCRIPTIVE STATISTICS - ECOMMERCE DATA")
        print("="*50)
        
        # Basic descriptive statistics
        print("Basic Statistics:")
        print(self.df.describe())
        
        # Calculate mean, median, mode for numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        print("\n" + "-"*30)
        print("MEAN, MEDIAN, MODE ANALYSIS")
        print("-"*30)
        
        stats_summary = []
        for col in numerical_cols:
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            mode_val = self.df[col].mode().iloc[0] if not self.df[col].mode().empty else np.nan
            std_val = self.df[col].std()
            skewness = self.df[col].skew()
            kurtosis = self.df[col].kurtosis()
            
            stats_summary.append({
                'Column': col,
                'Mean': round(mean_val, 2),
                'Median': round(median_val, 2),
                'Mode': round(mode_val, 2) if not pd.isna(mode_val) else 'N/A',
                'Std Dev': round(std_val, 2),
                'Skewness': round(skewness, 2),
                'Kurtosis': round(kurtosis, 2)
            })
        
        stats_df = pd.DataFrame(stats_summary)
        print(stats_df.to_string(index=False))
        
        return stats_df
    
    def categorical_analysis(self):
        """Analyze categorical variables"""
        print("\n" + "="*50)
        print("CATEGORICAL VARIABLES ANALYSIS - ECOMMERCE DATA")
        print("="*50)
        
        # Identify categorical columns
        categorical_cols = ['waterfront', 'view', 'condition', 'grade', 'zipcode']
        
        for col in categorical_cols:
            if col in self.df.columns:
                print(f"\n{col.upper()}:")
                print(f"Unique values: {self.df[col].nunique()}")
                print(f"Value counts:")
                print(self.df[col].value_counts().sort_index())
                
                # Calculate mode
                mode_val = self.df[col].mode().iloc[0] if not self.df[col].mode().empty else 'N/A'
                print(f"Mode: {mode_val}")
    
    def correlation_analysis(self):
        """Analyze correlations between variables"""
        print("\n" + "="*50)
        print("CORRELATION ANALYSIS - ECOMMERCE DATA")
        print("="*50)
        
        # Calculate correlation matrix for numerical variables
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numerical_cols].corr()
        
        print("Correlation Matrix:")
        print(correlation_matrix.round(3))
        
        # Find highly correlated variables
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:  # High correlation threshold
                    high_corr_pairs.append({
                        'Variable 1': correlation_matrix.columns[i],
                        'Variable 2': correlation_matrix.columns[j],
                        'Correlation': round(corr_val, 3)
                    })
        
        if high_corr_pairs:
            print("\nHighly Correlated Variables (|r| > 0.7):")
            high_corr_df = pd.DataFrame(high_corr_pairs)
            print(high_corr_df.to_string(index=False))
        else:
            print("\nNo highly correlated variables found (|r| > 0.7)")
        
        return correlation_matrix
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS - ECOMMERCE DATA")
        print("="*50)
        
        # Set up the plotting area
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Price distribution
        plt.subplot(3, 4, 1)
        plt.hist(self.df['price'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Price Distribution')
        plt.xlabel('Price')
        plt.ylabel('Frequency')
        
        # 2. Price vs Living Area
        plt.subplot(3, 4, 2)
        plt.scatter(self.df['sqft_living'], self.df['price'], alpha=0.5, color='coral')
        plt.title('Price vs Living Area')
        plt.xlabel('Square Feet Living')
        plt.ylabel('Price')
        
        # 3. Price vs Bedrooms
        plt.subplot(3, 4, 3)
        self.df.boxplot(column='price', by='bedrooms', ax=plt.gca())
        plt.title('Price by Bedrooms')
        plt.suptitle('')  # Remove default title
        
        # 4. Price vs Bathrooms
        plt.subplot(3, 4, 4)
        self.df.boxplot(column='price', by='bathrooms', ax=plt.gca())
        plt.title('Price by Bathrooms')
        plt.suptitle('')
        
        # 5. Correlation heatmap
        plt.subplot(3, 4, 5)
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numerical_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        plt.title('Correlation Heatmap')
        
        # 6. Year built distribution
        plt.subplot(3, 4, 6)
        plt.hist(self.df['yr_built'], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.title('Year Built Distribution')
        plt.xlabel('Year Built')
        plt.ylabel('Frequency')
        
        # 7. Waterfront properties
        plt.subplot(3, 4, 7)
        waterfront_counts = self.df['waterfront'].value_counts()
        plt.pie(waterfront_counts.values, labels=['No Waterfront', 'Waterfront'], 
                autopct='%1.1f%%', colors=['lightcoral', 'lightblue'])
        plt.title('Waterfront Properties')
        
        # 8. Grade distribution
        plt.subplot(3, 4, 8)
        grade_counts = self.df['grade'].value_counts().sort_index()
        plt.bar(grade_counts.index, grade_counts.values, color='gold', alpha=0.7)
        plt.title('Grade Distribution')
        plt.xlabel('Grade')
        plt.ylabel('Count')
        
        # 9. Price vs Grade
        plt.subplot(3, 4, 9)
        self.df.boxplot(column='price', by='grade', ax=plt.gca())
        plt.title('Price by Grade')
        plt.suptitle('')
        
        # 10. Living area vs Lot area
        plt.subplot(3, 4, 10)
        plt.scatter(self.df['sqft_lot'], self.df['sqft_living'], alpha=0.5, color='purple')
        plt.title('Living Area vs Lot Area')
        plt.xlabel('Square Feet Lot')
        plt.ylabel('Square Feet Living')
        
        # 11. Price by Condition
        plt.subplot(3, 4, 11)
        self.df.boxplot(column='price', by='condition', ax=plt.gca())
        plt.title('Price by Condition')
        plt.suptitle('')
        
        # 12. Price by View
        plt.subplot(3, 4, 12)
        self.df.boxplot(column='price', by='view', ax=plt.gca())
        plt.title('Price by View')
        plt.suptitle('')
        
        plt.tight_layout()
        plt.show()
        
        # Additional detailed plots
        self._create_detailed_plots()
    
    def _create_detailed_plots(self):
        """Create additional detailed visualizations"""
        # Price distribution with different scales
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Log scale price distribution
        axes[0, 0].hist(np.log1p(self.df['price']), bins=50, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Log Scale Price Distribution')
        axes[0, 0].set_xlabel('Log(Price + 1)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Price vs Year Built
        axes[0, 1].scatter(self.df['yr_built'], self.df['price'], alpha=0.5, color='coral')
        axes[0, 1].set_title('Price vs Year Built')
        axes[0, 1].set_xlabel('Year Built')
        axes[0, 1].set_ylabel('Price')
        
        # Price vs Square Feet Above
        axes[1, 0].scatter(self.df['sqft_above'], self.df['price'], alpha=0.5, color='lightgreen')
        axes[1, 0].set_title('Price vs Square Feet Above')
        axes[1, 0].set_xlabel('Square Feet Above')
        axes[1, 0].set_ylabel('Price')
        
        # Price vs Basement
        axes[1, 1].scatter(self.df['sqft_basement'], self.df['price'], alpha=0.5, color='gold')
        axes[1, 1].set_title('Price vs Square Feet Basement')
        axes[1, 1].set_xlabel('Square Feet Basement')
        axes[1, 1].set_ylabel('Price')
        
        plt.tight_layout()
        plt.show()
    
    def regression_analysis(self):
        """Perform regression analysis"""
        print("\n" + "="*50)
        print("REGRESSION ANALYSIS - ECOMMERCE DATA")
        print("="*50)
        
        # Prepare data for regression
        # Select numerical features (excluding price and id)
        feature_cols = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
                       'waterfront', 'view', 'condition', 'grade', 'sqft_above',
                       'sqft_basement', 'yr_built', 'yr_renovated', 'lat', 'long',
                       'sqft_living15', 'sqft_lot15']
        
        X = self.df[feature_cols]
        y = self.df['price']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Linear Regression
        print("Linear Regression Results:")
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        
        lr_mse = mean_squared_error(y_test, lr_pred)
        lr_r2 = r2_score(y_test, lr_pred)
        
        print(f"Mean Squared Error: {lr_mse:,.2f}")
        print(f"R-squared Score: {lr_r2:.4f}")
        print(f"RMSE: {np.sqrt(lr_mse):,.2f}")
        
        # Feature importance for linear regression
        feature_importance = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': lr_model.coef_
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        print("\nFeature Importance (Linear Regression Coefficients):")
        print(feature_importance.to_string(index=False))
        
        # Random Forest Regression
        print("\n" + "-"*30)
        print("Random Forest Regression Results:")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        rf_mse = mean_squared_error(y_test, rf_pred)
        rf_r2 = r2_score(y_test, rf_pred)
        
        print(f"Mean Squared Error: {rf_mse:,.2f}")
        print(f"R-squared Score: {rf_r2:.4f}")
        print(f"RMSE: {np.sqrt(rf_mse):,.2f}")
        
        # Feature importance for Random Forest
        rf_feature_importance = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\nFeature Importance (Random Forest):")
        print(rf_feature_importance.to_string(index=False))
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        sns.barplot(data=rf_feature_importance.head(10), x='Importance', y='Feature')
        plt.title('Top 10 Feature Importance (Random Forest)')
        plt.tight_layout()
        plt.show()
        
        # Plot actual vs predicted
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Linear Regression
        axes[0].scatter(y_test, lr_pred, alpha=0.5, color='blue')
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Price')
        axes[0].set_ylabel('Predicted Price')
        axes[0].set_title(f'Linear Regression (R² = {lr_r2:.4f})')
        
        # Random Forest
        axes[1].scatter(y_test, rf_pred, alpha=0.5, color='green')
        axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual Price')
        axes[1].set_ylabel('Predicted Price')
        axes[1].set_title(f'Random Forest (R² = {rf_r2:.4f})')
        
        plt.tight_layout()
        plt.show()
        
        return {
            'linear_regression': {'mse': lr_mse, 'r2': lr_r2, 'rmse': np.sqrt(lr_mse)},
            'random_forest': {'mse': rf_mse, 'r2': rf_r2, 'rmse': np.sqrt(rf_mse)},
            'feature_importance_lr': feature_importance,
            'feature_importance_rf': rf_feature_importance
        }
    
    def outlier_analysis(self):
        """Analyze outliers in the dataset"""
        print("\n" + "="*50)
        print("OUTLIER ANALYSIS - ECOMMERCE DATA")
        print("="*50)
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        outlier_summary = []
        for col in numerical_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(self.df)) * 100
            
            outlier_summary.append({
                'Column': col,
                'Outlier Count': outlier_count,
                'Outlier Percentage': round(outlier_percentage, 2),
                'Lower Bound': round(lower_bound, 2),
                'Upper Bound': round(upper_bound, 2)
            })
        
        outlier_df = pd.DataFrame(outlier_summary)
        print(outlier_df.to_string(index=False))
        
        # Create box plots for key variables
        key_vars = ['price', 'sqft_living', 'sqft_lot', 'bedrooms', 'bathrooms']
        available_vars = [var for var in key_vars if var in self.df.columns]
        
        if available_vars:
            plt.figure(figsize=(15, 10))
            for i, var in enumerate(available_vars, 1):
                plt.subplot(2, 3, i)
                self.df.boxplot(column=var, ax=plt.gca())
                plt.title(f'{var} - Box Plot')
            
            plt.tight_layout()
            plt.show()
        
        return outlier_df
    
    def run_complete_eda(self):
        """Run the complete EDA pipeline"""
        print("Starting Comprehensive EDA Analysis for Ecommerce Dataset...")
        print("Dataset: ecommerce_dataset.csv")
        print("="*60)
        
        # Run all analysis methods
        self.basic_info()
        missing_df = self.missing_values_analysis()
        stats_df = self.descriptive_statistics()
        self.categorical_analysis()
        corr_matrix = self.correlation_analysis()
        self.create_visualizations()
        regression_results = self.regression_analysis()
        outlier_df = self.outlier_analysis()
        
        print("\n" + "="*60)
        print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return {
            'missing_data': missing_df,
            'descriptive_stats': stats_df,
            'correlation_matrix': corr_matrix,
            'regression_results': regression_results,
            'outlier_analysis': outlier_df
        }

def main():
    """Main function to run the EDA"""
    print("Ecommerce Dataset EDA")
    print("="*30)
    print("Dataset: ecommerce_dataset.csv")
    
    # Load the ecommerce dataset
    try:
        eda = EcommerceEDA(data_path='ecommerce_dataset.csv')
        results = eda.run_complete_eda()
        print("\nEDA analysis completed successfully!")
    except FileNotFoundError:
        print("Error: ecommerce_dataset.csv not found!")
        print("Please ensure the file is in the current directory.")
        print("\nExample usage:")
        print("eda = EcommerceEDA(data_path='ecommerce_dataset.csv')")
        print("results = eda.run_complete_eda()")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please check your dataset file and try again.")

if __name__ == "__main__":
    main()
