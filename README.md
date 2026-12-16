# Predictive Analytics | Python + Machine Learning

## Project Overview

Predictive Analytics is a Python-based Machine Learning project designed to analyze historical retail sales data, identify sales patterns, evaluate predictive models, and forecast future sales.

The project uses Machine Learning algorithms to understand sales trends and generate future sales predictions.

## Objectives

- Analyze historical retail sales data.
- Perform data cleaning and preprocessing.
- Identify patterns and trends using Exploratory Data Analysis.
- Develop Machine Learning prediction models.
- Compare Linear Regression and Random Forest.
- Optimize model performance using hyperparameter tuning.
- Identify important predictive features.
- Generate future sales forecasts.
- Build an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib

## Machine Learning Algorithms

### 1. Linear Regression
Used as a baseline regression model for sales prediction.

### 2. Random Forest Regressor
Used to learn relationships between historical sales features and sales values.

### 3. Hyperparameter Optimization
RandomizedSearchCV and TimeSeriesSplit are used to search for improved Random Forest parameters.

## Features

- Historical Sales Analysis
- Exploratory Data Analysis
- Feature Engineering
- Actual vs Predicted Sales Visualization
- Model Performance Evaluation
- Linear Regression vs Random Forest Comparison
- Hyperparameter Tuning
- Feature Importance Analysis
- Permutation Importance
- Recursive Future Sales Forecasting
- Interactive Streamlit Dashboard
- CSV Report Downloads

## Model Evaluation Metrics

The models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

```text
Predictive-Analytics-ML/
│
├── dataset/
├── notebooks/
├── models/
├── dashboard/
│   └── app.py
├── visualizations/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project

```bash
cd Predictive-Analytics-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

## Future Sales Forecasting

The dashboard supports recursive future sales forecasting for periods between 7 and 30 days.

Forecasts are generated using historical sales and lag-based features.

These predictions are estimates and may differ from actual future sales.

## Limitations

- Future predictions depend on historical patterns.
- Forecast errors can accumulate during recursive prediction.
- Holidays, promotions and external market conditions are not fully incorporated.
- Model performance depends on the quality and coverage of the dataset.

## Future Enhancements

- Advanced time-series forecasting.
- Holiday and promotion integration.
- Additional Machine Learning algorithms.
- Improved forecasting accuracy.
- Model monitoring and automated retraining.

## Author

Shamini Govindharaj

## License

Add an appropriate open-source license if you intend to publish this project for reuse.
