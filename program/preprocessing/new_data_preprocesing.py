import pandas as pd

# Data preprocessor
class newDataPreprocessor:
    def __init__(self):
        pass

    # Intrerpolating data
    def interpolateData(self, df):
        # Kept for API compatibility: preserve observed session bars. Inserting
        # calendar days fabricates tradable prices and leaks future endpoints.
        if df.index.has_duplicates or not df.index.is_monotonic_increasing:
            raise ValueError('Price dates must be unique and sorted')
        return df.copy()
