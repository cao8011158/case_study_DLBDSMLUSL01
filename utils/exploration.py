import pandas as pd

def print_value_counts_all(df: pd.DataFrame, max_unique: int = 20) -> None:
    """
    Print value counts (including NaN) for each column in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.
    max_unique : int, optional
        Maximum number of unique values to display per column (default 20).
    """
    for col in df.columns:
        print(f"\n=== {col} ===")
        counts = df[col].value_counts(dropna=False).reset_index()
        counts.columns = [col, "count"]
        if len(counts) > max_unique:
            print(counts.head(max_unique))
            print(f"... ({len(counts) - max_unique} more unique values)")
        else:
            print(counts)