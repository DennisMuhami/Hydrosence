import os
import pandas as pd
import numpy as np

def load_and_clean_data(base_path=None):
    """
    Loads, cleans, and executes IQR outlier filtration on the HydroSense-Kenya dataset.
    Can be seamlessly imported into any workspace notebook for modeling.
    """
    # 1. Handle relative pathing dynamically based on module location, not current working directory
    if base_path is None:
        base_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
    else:
        if os.path.basename(base_path).lower() == "data":
            base_path = os.path.join(base_path, "processed")
        elif os.path.basename(base_path).lower() == "raw":
            base_path = os.path.join(os.path.dirname(base_path), "processed")
        elif os.path.basename(base_path).lower() == "src":
            base_path = os.path.join(os.path.dirname(base_path), "data", "processed")

    file_path = os.path.join(base_path, "cleaned_telemetry_data.csv")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Could not locate the project dataset asset at: '{file_path}'. "
            f"Verify your directory pathways or run the dataset generator script."
        )

    # 2. Ingest data and handle explicit missing value strings
    df = pd.read_csv(file_path, na_values=["NA", "null", "missing", ""])
    
    # 3. Handle basic missing data via Imputation
    df = df.ffill().fillna(df.select_dtypes(include=[np.number]).mean())
    
    # 4. Execute Statistical IQR Cleaning Fences to strip out high-frequency noise
    target_features = ['soil_moisture_pct', 'pump_power_watts', 'pump_flow_lpm']
    for feature in target_features:
        if feature in df.columns:
            q1 = df[feature].quantile(0.25)
            q3 = df[feature].quantile(0.75)
            iqr = q3 - q1
            
            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)
            
            # Clip outlier spikes directly back to safe mathematical boundaries
            df[feature] = np.clip(df[feature], lower_bound, upper_bound)
            
    return df

if __name__ == "__main__":
    try:
        test_df = load_and_clean_data()
        print("\n--- HydroSense-Kenya Data Pipeline Integration Check Success ---")
        print(f"Data Matrix Dimension: {test_df.shape[0]} Rows across {test_df.shape[1]} Structural Columns.")
        print("\nCleaned Matrix Descriptive Engineering Snapshot:")
        print(test_df[['soil_moisture_pct', 'pump_power_watts', 'pump_flow_lpm']].describe().loc[['mean', 'std', 'min', 'max']])
    except Exception as e:
        print(f" Structural Execution Error Encountered: {e}")