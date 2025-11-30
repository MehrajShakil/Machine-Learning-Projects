# Predict Traffic Volume

A machine learning project to predict traffic volume using regression models with data visualization using Seaborn and Matplotlib.

## Overview

This project aims to build predictive models to forecast traffic volume based on historical traffic data and various features. The analysis includes exploratory data analysis and visualization using Seaborn and Matplotlib.

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- seaborn
- matplotlib

## Setup

1. Navigate to the project directory:
```bash
cd Predict_Traffic_Volume
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
Predict_Traffic_Volume/
├── data/              # Datasets (raw and processed)
├── models/            # Trained model files
├── notebooks/         # Jupyter notebooks for EDA and experiments
├── src/               # Source code (data processing, models, utilities)
├── README.md          # This file
└── requirements.txt   # Project dependencies
```

## Usage

1. Prepare your data in the `data/` folder
2. Run analysis notebooks in the `notebooks/` folder
3. Train models using scripts in the `src/` folder
4. Saved models will be stored in the `models/` folder

## Regression Models

This project implements and compares three regression models:

### 1. Linear Regression
- **Description**: A fundamental linear approach that models the relationship between features and target variable
- **Use Case**: Good baseline model for understanding linear relationships in traffic volume
- **Advantages**: Interpretable, fast training, low computational overhead

### 2. Decision Tree Regressor
- **Description**: A tree-based model that captures non-linear relationships through recursive feature partitioning
- **Use Case**: Identifies important features and handles non-linear patterns in traffic data
- **Advantages**: Interpretable, handles non-linear relationships, no feature scaling required

### 3. Random Forest Regressor
- **Description**: An ensemble method combining multiple decision trees to improve prediction robustness
- **Use Case**: Production-level predictions with reduced overfitting and improved generalization
- **Advantages**: High accuracy, handles non-linear relationships, reduces overfitting, feature importance insights

## Model Evaluation

Models are evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## Visualizations

This project uses:
- **Seaborn** for statistical data visualization
- **Matplotlib** for detailed plotting and customization