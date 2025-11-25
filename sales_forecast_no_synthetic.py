### 🧮 **File 4: `sales_forecast_no_synthetic.py`**

import pandas as pd
import numpy as np
import argparse
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

# ----------------------------------------
# Argument parser
# ----------------------------------------
parser = argparse.ArgumentParser(description="Sales Forecasting Model (No Synthetic Data)")
parser.add_argument('--csv', type=str, default=os.path.join('your_data', 'data.csv'),
                    help="Path to your CSV file")
parser.add_argument('--date_col', type=str, default='Date', help="Name of the date column")
parser.add_argument('--target_col', type=str, default='Sales', help="Name of the target column (sales)")
parser.add_argument('--plot', action='store_true', help="Generate visualization plots")
args = parser.parse_args()

csv_path = args.csv
date_col = args.date_col
target_col = args.target_col
generate_plots = args.plot

# ----------------------------------------
# Load CSV
# ----------------------------------------
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ CSV file not found at: {csv_path}\n"
                            f"Please place your data file inside the 'your_data/' folder.")
print(f"✅ Loading data from: {csv_path}")
data = pd.read_csv(csv_path)

# ----------------------------------------
# Data Quality Check
# ----------------------------------------
print(f"📊 Input data: {len(data)} rows, {len(data.columns)} columns")
print(f"📅 Date range: {data[date_col].min()} to {data[date_col].max()}")
print(f"🎯 Unique values in target column: {data[target_col].nunique()}")
print(f"🔍 Missing values before cleaning: {data.isnull().sum().sum()}")

if date_col not in data.columns or target_col not in data.columns:
    raise KeyError(f"Date column '{date_col}' or target column '{target_col}' not found in data columns: {list(data.columns)}")

# ----------------------------------------
# Preprocessing
# ----------------------------------------
data[date_col] = pd.to_datetime(data[date_col])
data = data.sort_values(by=date_col)

# Create time-based features
data['month'] = data[date_col].dt.month
data['day'] = data[date_col].dt.day
data['dayofweek'] = data[date_col].dt.dayofweek
data['year'] = data[date_col].dt.year

# Create lag features (avoiding data leakage)
data['lag1'] = data[target_col].shift(1)
data['lag7'] = data[target_col].shift(7)

# Create rolling mean with proper shifting to avoid data leakage
data['rolling_mean_7'] = data[target_col].shift(1).rolling(window=7).mean().shift(1)

# Handle missing values properly
initial_count = len(data)
data = data.dropna()
print(f"✅ Rows after cleaning: {len(data)} (removed {initial_count - len(data)} rows)")
print(f"✅ Missing values after cleaning: {data.isnull().sum().sum()}")

# ----------------------------------------
# Exploratory Data Analysis (EDA) Plots
# ----------------------------------------
if generate_plots:
    print("📊 Generating exploratory data analysis plots...")
    
    # Create EDA directory
    os.makedirs('plots', exist_ok=True)
    
    # Plot 1: Sales trend over time
    plt.figure(figsize=(12, 6))
    plt.plot(data[date_col], data[target_col], linewidth=1, alpha=0.7)
    plt.title('Sales Trend Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('plots/sales_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Monthly sales distribution
    plt.figure(figsize=(10, 6))
    monthly_sales = data.groupby('month')[target_col].mean()
    plt.bar(monthly_sales.index, monthly_sales.values, color='skyblue', alpha=0.7)
    plt.title('Average Sales by Month', fontsize=14, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Average Sales')
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig('plots/monthly_sales.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Sales by day of week
    plt.figure(figsize=(10, 6))
    daily_sales = data.groupby('dayofweek')[target_col].mean()
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    plt.bar(days, daily_sales.values, color='lightcoral', alpha=0.7)
    plt.title('Average Sales by Day of Week', fontsize=14, fontweight='bold')
    plt.xlabel('Day of Week')
    plt.ylabel('Average Sales')
    plt.tight_layout()
    plt.savefig('plots/daily_sales.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: Sales distribution
    plt.figure(figsize=(10, 6))
    plt.hist(data[target_col], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.title('Sales Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Sales')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('plots/sales_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ EDA plots saved in 'plots/' directory")

# ----------------------------------------
# Train/Validation split (Time Series)
# ----------------------------------------
# Use time-based split instead of random shuffle for time series
split_index = int(len(data) * 0.8)
X = data[['month', 'day', 'dayofweek', 'lag1', 'lag7', 'rolling_mean_7']]
y = data[target_col]

X_train, X_val = X[:split_index], X[split_index:]
y_train, y_val = y[:split_index], y[split_index:]

print(f"📈 Training set: {len(X_train)} rows ({len(X_train)/len(X)*100:.1f}%)")
print(f"📊 Validation set: {len(X_val)} rows ({len(X_val)/len(X)*100:.1f}%)")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# ----------------------------------------
# Train LightGBM Model
# ----------------------------------------
train_data = lgb.Dataset(X_train_scaled, label=y_train)
val_data = lgb.Dataset(X_val_scaled, label=y_val, reference=train_data)

print("🚀 Training LightGBM model...")
model = lgb.train(
    {
        'objective': 'regression',
        'metric': 'rmse',
        'verbose': -1,
        'learning_rate': 0.1,
        'num_leaves': 31,
        'feature_fraction': 0.8
    },
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, val_data],
    valid_names=['train', 'validation'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=100)
    ]
)

# ----------------------------------------
# Model Evaluation
# ----------------------------------------
y_pred = model.predict(X_val_scaled, num_iteration=model.best_iteration)

# Calculate metrics
metrics = {
    'MAE': mean_absolute_error(y_val, y_pred),
    'RMSE': mean_squared_error(y_val, y_pred, squared=False),
    'MAPE%': np.mean(np.abs((y_val - y_pred) / np.maximum(y_val, 1))) * 100  # Avoid division by zero
}

print("\n📊 Validation Metrics:")
for metric, value in metrics.items():
    print(f"   {metric}: {value:.4f}")

# Calculate prediction intervals
residuals = y_val - y_pred
std_dev = np.std(residuals)
print(f"📏 Standard deviation of residuals: {std_dev:.4f}")

# ----------------------------------------
# Feature Importance Plot
# ----------------------------------------
if generate_plots:
    print("📊 Generating model evaluation plots...")
    
    # Plot feature importance
    feature_names = X.columns.tolist()
    importance = model.feature_importance(importance_type='gain')
    feature_imp = pd.DataFrame({'feature': feature_names, 'importance': importance})
    feature_imp = feature_imp.sort_values('importance', ascending=True)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_imp['feature'], feature_imp['importance'], color='royalblue', alpha=0.7)
    plt.title('Feature Importance', fontsize=14, fontweight='bold')
    plt.xlabel('Importance (Gain)')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot actual vs predicted values
    plt.figure(figsize=(12, 6))
    plt.plot(y_val.values, label='Actual', alpha=0.7, linewidth=2)
    plt.plot(y_pred, label='Predicted', alpha=0.7, linewidth=2)
    plt.title('Actual vs Predicted Sales (Validation Set)', fontsize=14, fontweight='bold')
    plt.xlabel('Time Index')
    plt.ylabel('Sales')
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot residuals
    plt.figure(figsize=(12, 6))
    plt.scatter(y_pred, residuals, alpha=0.6, color='coral')
    plt.axhline(y=0, color='red', linestyle='--', linewidth=1)
    plt.title('Residuals vs Predicted Values', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Sales')
    plt.ylabel('Residuals')
    plt.tight_layout()
    plt.savefig('plots/residuals_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

# ----------------------------------------
# Generate Forecast
# ----------------------------------------
# Use last 30 days to forecast next 30 days
future_X = X.tail(30)
future_X_scaled = scaler.transform(future_X)
future_preds = model.predict(future_X_scaled, num_iteration=model.best_iteration)

# Create forecast with confidence intervals
future_dates = pd.date_range(start=data[date_col].iloc[-1] + pd.Timedelta(days=1), periods=30)
forecast_df = pd.DataFrame({
    date_col: future_dates,
    'Forecasted_Sales': future_preds,
    'Forecast_Lower': future_preds - 1.96 * std_dev,  # 95% confidence interval
    'Forecast_Upper': future_preds + 1.96 * std_dev
})

# Ensure no negative forecasts
forecast_df['Forecast_Lower'] = forecast_df['Forecast_Lower'].clip(lower=0)
forecast_df['Forecasted_Sales'] = forecast_df['Forecasted_Sales'].clip(lower=0)

# ----------------------------------------
# Forecast Visualization
# ----------------------------------------
if generate_plots:
    print("📊 Generating forecast visualization...")
    
    # Plot historical data and forecast
    plt.figure(figsize=(14, 8))
    
    # Plot historical data (last 90 days for clarity)
    historical_cutoff = max(0, len(data) - 90)
    historical_dates = data[date_col].iloc[historical_cutoff:]
    historical_sales = data[target_col].iloc[historical_cutoff:]
    
    plt.plot(historical_dates, historical_sales, label='Historical Sales', 
             color='blue', linewidth=2, alpha=0.8)
    
    # Plot forecast with confidence interval
    plt.plot(forecast_df[date_col], forecast_df['Forecasted_Sales'], 
             label='Forecast', color='red', linewidth=2, linestyle='--')
    plt.fill_between(forecast_df[date_col], 
                    forecast_df['Forecast_Lower'], 
                    forecast_df['Forecast_Upper'], 
                    color='red', alpha=0.2, label='95% Confidence Interval')
    
    plt.title('Sales Forecast with Confidence Intervals', fontsize=16, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/forecast_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Model evaluation plots saved in 'plots/' directory")

# ----------------------------------------
# Save Results
# ----------------------------------------
forecast_df.to_csv('forecast_output_no_synth.csv', index=False)
joblib.dump(model, 'sales_model_no_synth.pkl')
joblib.dump(scaler, 'scaler_no_synth.pkl')

print("\n✅ Model saved as 'sales_model_no_synth.pkl'")
print("✅ Scaler saved as 'scaler_no_synth.pkl'")
print("✅ Forecasts saved as 'forecast_output_no_synth.csv'")
print(f"📅 Forecast period: {forecast_df[date_col].min()} to {forecast_df[date_col].max()}")

if generate_plots:
    print("📈 Visualization plots saved in 'plots/' directory")
    print("   - sales_trend.png")
    print("   - monthly_sales.png") 
    print("   - daily_sales.png")
    print("   - sales_distribution.png")
    print("   - feature_importance.png")
    print("   - actual_vs_predicted.png")
    print("   - residuals_plot.png")
    print("   - forecast_plot.png")

print("\n🎉 Sales forecasting completed successfully!")
