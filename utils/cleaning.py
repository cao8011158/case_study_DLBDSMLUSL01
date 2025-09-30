import numpy as np
import pandas as pd

def replace_common_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace common string placeholders with NaN across the DataFrame.
    Numeric values like 99/999 are NOT replaced here (too risky).
    """

    # Define common string placeholders
    missing_values_str = [
        "NO DATA ENTERED", "UNKNOWN", "MISSING",
        "N/A", "NA", "NULL", ".", "..", "-", "--", "",'(X)', "**"
    ]

    # Replace case-sensitive and Lowercase variants
    df = df.replace(missing_values_str, np.nan)
    df = df.replace([val.lower() for val in missing_values_str], np.nan)

    return df
