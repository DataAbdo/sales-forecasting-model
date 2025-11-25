# 📈 Sales Forecasting Model

A powerful LightGBM-based time series forecasting model for sales prediction with comprehensive visualizations and analytics.

## ✨ Features

- 🎯 **Accurate Predictions**: LightGBM ensemble learning with early stopping
- 📊 **Comprehensive EDA**: Automated exploratory data analysis with 8+ visualization types
- 🔮 **Forecast Visualization**: Interactive plots with 95% confidence intervals
- ⚡ **Fast Training**: Optimized for performance with proper time series splitting
- 📈 **Time Series Features**: Lags, rolling means, seasonal patterns with data leakage prevention
- 🛡️ **Production Ready**: Model persistence, scaler saving, and error handling

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

```bash
# Clone repository
git clone https://github.com/your-username/sales-forecasting-model.git
cd sales-forecasting-model

# Install dependencies
pip install -r requirements.txt

Basic Usage

# Generate sample data first
python sample_data.py

# Run with sample data and generate visualizations
python sales_forecast_no_synthetic.py --csv sample_data.csv --date_col Date --target_col Sales --plot
With Your Own Data

# Place your data in your_data/ folder
python sales_forecast_no_synthetic.py --csv your_data/data.csv --date_col Date --target_col Sales --plot

📊 Command Line Arguments

Argument	Description	Default

--csv	Path to CSV file	your_data/data.csv
--date_col	Name of date column	Date
--target_col	Name of target sales column	Sales
--plot	Generate visualization plots	False

📁 Project Structure

sales-forecasting-model/
├── sales_forecast_no_synthetic.py  # Main model script
├── sample_data.py                  # Sample data generator
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
├── LICENSE                         # MIT License
├── your_data/                      # Your data folder (not tracked)
│   └── data.csv                    # Your sales data
└── plots/                          # Generated visualizations (auto-created)
    ├── sales_trend.png
    ├── monthly_sales.png
    ├── daily_sales.png
    ├── sales_distribution.png
    ├── feature_importance.png
    ├── actual_vs_predicted.png
    ├── residuals_plot.png
    └── forecast_plot.png
📈 Output Files

sales_model_no_synth.pkl: Trained LightGBM model

scaler_no_synth.pkl: Fitted StandardScaler for features

forecast_output_no_synth.csv: 30-day forecasts with confidence intervals

plots/: Directory with 8 comprehensive visualization plots

🔧 Model Details

Features Engineering

Temporal features: month, day, dayofweek

Lag features: lag1, lag7

Rolling statistics: 7-day moving average

Proper data leakage prevention

Validation Metrics

MAE (Mean Absolute Error)

RMSE (Root Mean Square Error)

MAPE% (Mean Absolute Percentage Error)

Visualization Suite

Sales Trend: Historical sales pattern

Monthly Patterns: Seasonal analysis

Weekly Patterns: Day-of-week effects

Distribution: Sales data distribution

Feature Importance: Model interpretability

Actual vs Predicted: Model performance

Residual Analysis: Error patterns

Forecast Plot: Future predictions with confidence intervals

🤝 Contributing

Fork the repository

Create a feature branch (git checkout -b feature/amazing-feature)

Commit your changes (git commit -m 'Add amazing feature')

Push to the branch (git push origin feature/amazing-feature)

Open a Pull Request

📄 License
Distributed under the MIT License. See LICENSE file for more information.

🐛 Issues
If you encounter any problems, please open an issue with:

Your Python version

Error message

Sample of your data structure

# Install dependencies
pip install -r requirements.txt
