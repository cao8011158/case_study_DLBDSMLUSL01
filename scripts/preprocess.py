"""
Data preprocessing utilities for policing equity analysis.

This module provides functions for loading, cleaning, and preparing
policing data for analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(file_path, **kwargs):
    """
    Load data from various file formats.
    
    Parameters
    ----------
    file_path : str or Path
        Path to the data file
    **kwargs
        Additional arguments passed to pandas read function
        
    Returns
    -------
    pd.DataFrame
        Loaded data
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Determine file type and load accordingly
    if file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path, **kwargs)
    elif file_path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path, **kwargs)
    elif file_path.suffix.lower() == '.parquet':
        df = pd.read_parquet(file_path, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info(f"Loaded data with shape: {df.shape}")
    return df


def clean_data(df, drop_duplicates=True, handle_missing='drop'):
    """
    Clean the dataset by handling missing values and duplicates.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    drop_duplicates : bool, default True
        Whether to drop duplicate rows
    handle_missing : str, default 'drop'
        How to handle missing values: 'drop', 'fill', or 'keep'
        
    Returns
    -------
    pd.DataFrame
        Cleaned dataframe
    """
    df_clean = df.copy()
    
    # Handle duplicates
    if drop_duplicates:
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_rows = initial_rows - len(df_clean)
        if removed_rows > 0:
            logger.info(f"Removed {removed_rows} duplicate rows")
    
    # Handle missing values
    missing_info = df_clean.isnull().sum()
    if missing_info.sum() > 0:
        logger.info(f"Missing values found:\n{missing_info[missing_info > 0]}")
        
        if handle_missing == 'drop':
            df_clean = df_clean.dropna()
            logger.info("Dropped rows with missing values")
        elif handle_missing == 'fill':
            # Fill numeric columns with median, categorical with mode
            for col in df_clean.columns:
                if df_clean[col].dtype in ['int64', 'float64']:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                else:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
            logger.info("Filled missing values")
    
    logger.info(f"Data shape after cleaning: {df_clean.shape}")
    return df_clean


def standardize_columns(df, column_mapping=None):
    """
    Standardize column names and types.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    column_mapping : dict, optional
        Dictionary mapping old column names to new ones
        
    Returns
    -------
    pd.DataFrame
        Dataframe with standardized columns
    """
    df_std = df.copy()
    
    # Apply column mapping if provided
    if column_mapping:
        df_std = df_std.rename(columns=column_mapping)
        logger.info(f"Renamed columns: {column_mapping}")
    
    # Standardize column names (lowercase, replace spaces with underscores)
    df_std.columns = df_std.columns.str.lower().str.replace(' ', '_')
    
    # Convert date columns if they exist
    date_columns = [col for col in df_std.columns if 'date' in col or 'time' in col]
    for col in date_columns:
        try:
            df_std[col] = pd.to_datetime(df_std[col])
            logger.info(f"Converted {col} to datetime")
        except:
            logger.warning(f"Could not convert {col} to datetime")
    
    return df_std


def create_features(df):
    """
    Create additional features for analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
        
    Returns
    -------
    pd.DataFrame
        Dataframe with additional features
    """
    df_features = df.copy()
    
    # Add time-based features if date columns exist
    date_columns = [col for col in df_features.columns if df_features[col].dtype == 'datetime64[ns]']
    
    for col in date_columns:
        df_features[f'{col}_year'] = df_features[col].dt.year
        df_features[f'{col}_month'] = df_features[col].dt.month
        df_features[f'{col}_dayofweek'] = df_features[col].dt.dayofweek
        df_features[f'{col}_hour'] = df_features[col].dt.hour
    
    # Add derived features
    if 'age' in df_features.columns:
        df_features['age_group'] = pd.cut(df_features['age'], 
                                        bins=[0, 18, 25, 35, 50, 100], 
                                        labels=['<18', '18-24', '25-34', '35-49', '50+'])
    
    logger.info(f"Created additional features. New shape: {df_features.shape}")
    return df_features


def save_processed_data(df, output_path, format='csv'):
    """
    Save processed data to file.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to save
    output_path : str or Path
        Output file path
    format : str, default 'csv'
        Output format: 'csv', 'parquet', or 'pickle'
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'csv':
        df.to_csv(output_path, index=False)
    elif format == 'parquet':
        df.to_parquet(output_path, index=False)
    elif format == 'pickle':
        df.to_pickle(output_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    logger.info(f"Saved processed data to: {output_path}")


def get_data_summary(df):
    """
    Generate a summary of the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
        
    Returns
    -------
    dict
        Summary statistics and information
    """
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
        'categorical_summary': {}
    }
    
    # Add categorical column summaries
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        summary['categorical_summary'][col] = {
            'unique_values': df[col].nunique(),
            'most_common': df[col].value_counts().head().to_dict()
        }
    
    return summary


if __name__ == "__main__":
    # Example usage
    print("Data preprocessing utilities loaded successfully!")
    print("Available functions:")
    print("- load_data(): Load data from various formats")
    print("- clean_data(): Clean data by handling missing values and duplicates")
    print("- standardize_columns(): Standardize column names and types")
    print("- create_features(): Create additional features for analysis")
    print("- save_processed_data(): Save processed data to file")
    print("- get_data_summary(): Generate dataset summary")
