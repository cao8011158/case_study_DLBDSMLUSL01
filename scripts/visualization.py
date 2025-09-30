"""
Visualization utilities for policing equity analysis.

This module provides functions for creating plots and visualizations
specific to policing data analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def setup_plot_style(figsize=(10, 6), style='whitegrid'):
    """
    Set up consistent plotting style.
    
    Parameters
    ----------
    figsize : tuple, default (10, 6)
        Default figure size
    style : str, default 'whitegrid'
        Seaborn style
    """
    sns.set_style(style)
    plt.rcParams['figure.figsize'] = figsize
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12


def plot_distribution(data, column, title=None, bins=30, figsize=(10, 6)):
    """
    Plot distribution of a single variable.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    column : str
        Column name to plot
    title : str, optional
        Plot title
    bins : int, default 30
        Number of bins for histogram
    figsize : tuple, default (10, 6)
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if data[column].dtype in ['object', 'category']:
        # Categorical data
        value_counts = data[column].value_counts()
        value_counts.plot(kind='bar', ax=ax)
        ax.set_xlabel(column)
        ax.set_ylabel('Count')
        plt.xticks(rotation=45)
    else:
        # Numerical data
        ax.hist(data[column].dropna(), bins=bins, alpha=0.7, edgecolor='black')
        ax.set_xlabel(column)
        ax.set_ylabel('Frequency')
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Distribution of {column}')
    
    plt.tight_layout()
    return fig, ax


def plot_correlation_heatmap(data, title="Correlation Matrix", figsize=(12, 10)):
    """
    Plot correlation heatmap for numerical variables.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    title : str, default "Correlation Matrix"
        Plot title
    figsize : tuple, default (12, 10)
        Figure size
    """
    # Select only numerical columns
    numeric_data = data.select_dtypes(include=[np.number])
    
    if numeric_data.empty:
        logger.warning("No numerical columns found for correlation analysis")
        return None, None
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculate correlation matrix
    corr_matrix = numeric_data.corr()
    
    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                ax=ax)
    
    ax.set_title(title)
    plt.tight_layout()
    return fig, ax


def plot_demographic_breakdown(data, demographic_col, outcome_col, 
                              title=None, figsize=(12, 8)):
    """
    Plot demographic breakdown of outcomes.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    demographic_col : str
        Demographic variable column name
    outcome_col : str
        Outcome variable column name
    title : str, optional
        Plot title
    figsize : tuple, default (12, 8)
        Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Count plot
    sns.countplot(data=data, x=demographic_col, hue=outcome_col, ax=ax1)
    ax1.set_title(f'Count by {demographic_col} and {outcome_col}')
    ax1.tick_params(axis='x', rotation=45)
    
    # Proportion plot
    prop_data = data.groupby([demographic_col, outcome_col]).size().unstack(fill_value=0)
    prop_data = prop_data.div(prop_data.sum(axis=1), axis=0)
    prop_data.plot(kind='bar', stacked=True, ax=ax2)
    ax2.set_title(f'Proportion by {demographic_col} and {outcome_col}')
    ax2.set_ylabel('Proportion')
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend(title=outcome_col)
    
    if title:
        fig.suptitle(title, fontsize=16)
    
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_temporal_patterns(data, date_col, outcome_col, 
                          title=None, figsize=(15, 8)):
    """
    Plot temporal patterns in the data.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    date_col : str
        Date column name
    outcome_col : str
        Outcome column name
    title : str, optional
        Plot title
    figsize : tuple, default (15, 8)
        Figure size
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize)
    
    # Daily patterns
    daily_data = data.groupby([data[date_col].dt.date, outcome_col]).size().unstack(fill_value=0)
    daily_data.plot(ax=ax1)
    ax1.set_title('Daily Patterns')
    ax1.set_ylabel('Count')
    ax1.legend(title=outcome_col)
    
    # Hourly patterns
    hourly_data = data.groupby([data[date_col].dt.hour, outcome_col]).size().unstack(fill_value=0)
    hourly_data.plot(ax=ax2)
    ax2.set_title('Hourly Patterns')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Count')
    ax2.legend(title=outcome_col)
    
    # Day of week patterns
    dow_data = data.groupby([data[date_col].dt.day_name(), outcome_col]).size().unstack(fill_value=0)
    dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_data = dow_data.reindex(dow_order)
    dow_data.plot(kind='bar', ax=ax3)
    ax3.set_title('Day of Week Patterns')
    ax3.set_xlabel('Day of Week')
    ax3.set_ylabel('Count')
    ax3.legend(title=outcome_col)
    ax3.tick_params(axis='x', rotation=45)
    
    if title:
        fig.suptitle(title, fontsize=16)
    
    plt.tight_layout()
    return fig, (ax1, ax2, ax3)


def plot_geographic_patterns(data, lat_col, lon_col, outcome_col,
                            title=None, figsize=(12, 8)):
    """
    Plot geographic patterns in the data.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    lat_col : str
        Latitude column name
    lon_col : str
        Longitude column name
    outcome_col : str
        Outcome column name
    title : str, optional
        Plot title
    figsize : tuple, default (12, 8)
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create scatter plot
    for outcome in data[outcome_col].unique():
        subset = data[data[outcome_col] == outcome]
        ax.scatter(subset[lon_col], subset[lat_col], 
                  label=outcome, alpha=0.6, s=20)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(title or f'Geographic Distribution by {outcome_col}')
    ax.legend(title=outcome_col)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, ax


def plot_clustering_results(data, x_col, y_col, cluster_col,
                           title=None, figsize=(10, 8)):
    """
    Plot clustering results.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data with cluster assignments
    x_col : str
        X-axis column name
    y_col : str
        Y-axis column name
    cluster_col : str
        Cluster assignment column name
    title : str, optional
        Plot title
    figsize : tuple, default (10, 8)
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot clusters
    for cluster in sorted(data[cluster_col].unique()):
        if pd.isna(cluster):
            continue
        subset = data[data[cluster_col] == cluster]
        ax.scatter(subset[x_col], subset[y_col], 
                  label=f'Cluster {cluster}', alpha=0.7, s=30)
    
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f'Clustering Results: {x_col} vs {y_col}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, ax


def save_plot(fig, filename, output_dir='results/figures', dpi=300):
    """
    Save plot to file.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Output filename
    output_dir : str, default 'results/figures'
        Output directory
    dpi : int, default 300
        Resolution for saved image
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    filepath = output_path / filename
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    logger.info(f"Plot saved to: {filepath}")


def create_summary_dashboard(data, key_columns, title="Data Summary Dashboard"):
    """
    Create a summary dashboard with multiple plots.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input data
    key_columns : list
        List of key columns to include in dashboard
    title : str, default "Data Summary Dashboard"
        Dashboard title
    """
    n_cols = min(3, len(key_columns))
    n_rows = (len(key_columns) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(key_columns):
        if i < len(axes):
            if data[col].dtype in ['object', 'category']:
                data[col].value_counts().head(10).plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'{col} (Top 10)')
                axes[i].tick_params(axis='x', rotation=45)
            else:
                axes[i].hist(data[col].dropna(), bins=30, alpha=0.7)
                axes[i].set_title(f'{col} Distribution')
            axes[i].set_ylabel('Count')
    
    # Hide unused subplots
    for i in range(len(key_columns), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig, axes


if __name__ == "__main__":
    # Example usage
    print("Visualization utilities loaded successfully!")
    print("Available functions:")
    print("- setup_plot_style(): Set consistent plotting style")
    print("- plot_distribution(): Plot distribution of a single variable")
    print("- plot_correlation_heatmap(): Plot correlation heatmap")
    print("- plot_demographic_breakdown(): Plot demographic breakdown")
    print("- plot_temporal_patterns(): Plot temporal patterns")
    print("- plot_geographic_patterns(): Plot geographic patterns")
    print("- plot_clustering_results(): Plot clustering results")
    print("- save_plot(): Save plot to file")
    print("- create_summary_dashboard(): Create summary dashboard")
