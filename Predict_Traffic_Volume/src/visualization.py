"""
Visualization module for traffic volume analysis using Seaborn and Matplotlib
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def set_style():
    """Set default visualization style"""
    sns.set_style("whitegrid")
    sns.set_palette("husl")


def plot_distribution(data, column, figsize=(10, 6)):
    """Plot distribution of a variable"""
    set_style()
    plt.figure(figsize=figsize)
    sns.histplot(data=data, x=column, kde=True)
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(data, figsize=(10, 8)):
    """Plot correlation heatmap of numerical features"""
    set_style()
    plt.figure(figsize=figsize)
    correlation = data.corr(numeric_only=True)
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(y_test, y_pred, figsize=(10, 6)):
    """Plot actual vs predicted values"""
    set_style()
    plt.figure(figsize=figsize)
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Traffic Volume')
    plt.ylabel('Predicted Traffic Volume')
    plt.title('Actual vs Predicted Traffic Volume')
    plt.tight_layout()
    plt.show()


def plot_residuals(y_test, y_pred, figsize=(12, 5)):
    """Plot residual analysis"""
    set_style()
    residuals = y_test - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Residuals distribution
    axes[0].hist(residuals, bins=30, edgecolor='black')
    axes[0].set_xlabel('Residuals')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Residuals Distribution')
    
    # Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.5)
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted Values')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residuals vs Predicted Values')
    
    plt.tight_layout()
    plt.show()
