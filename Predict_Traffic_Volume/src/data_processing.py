"""
Data processing module for traffic volume prediction
"""

import pandas as pd
import numpy as np


def load_data(filepath):
    """Load traffic data from CSV file"""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        print(f"Error: File {filepath} not found")
        return None


def preprocess_data(df):
    """Clean and preprocess traffic data"""
    if df is None:
        return None
    
    # Make a copy to avoid modifying original
    data = df.copy()
    
    # Handle missing values
    data = data.dropna()
    
    return data


def split_features_target(df, target_column):
    """Split features and target variable"""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y
