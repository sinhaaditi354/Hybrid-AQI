# preprocess.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Default expected column names (we'll auto-detect common variants)
EXPECTED = {
    "datetime": ["datetime", "date", "time", "timestamp"],
    "pm25": ["pm25", "pm2.5", "pm_2_5", "PM2.5", "PM25", "pm_25"],
    "pm10": ["pm10", "PM10", "pm_10"],
    "no2": ["no2", "NO2", "no_2"],
    "co": ["co", "CO"],
    "temp": ["temp", "temperature", "Temperature", "TEMP"],
    "humidity": ["humidity", "Humidity", "RH"],
    "aqi": ["aqi", "AQI", "air_quality_index"]
}

def pick_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def detect_columns(df):
    mapping = {}
    for key, cand in EXPECTED.items():
        found = pick_column(df, cand)
        mapping[key] = found
    return mapping

def generate_synthetic(path="data/aqi.csv", n=2000, seed=42):
    np.random.seed(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="h")  # lowercase 'h' to avoid warning
    pm25 = np.clip(np.random.normal(60, 30, n), 5, 400)
    pm10 = np.clip(pm25 * np.random.uniform(1,1.5,n), 10, 500)
    no2 = np.clip(np.random.normal(40, 20, n), 5, 300)
    co = np.clip(np.random.normal(0.8, 0.4, n), 0.1, 10)
    temp = np.random.normal(25,5,n)
    humidity = np.clip(np.random.normal(60,15,n), 5, 100)
    aqi = 0.5*pm25 + 0.2*pm10 + 0.2*no2 + np.random.normal(0,10,n)
    df = pd.DataFrame({
        "datetime": idx,
        "pm25": pm25,
        "pm10": pm10,
        "no2": no2,
        "co": co,
        "temp": temp,
        "humidity": humidity,
        "aqi": np.clip(aqi, 0, 500)
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Synthetic data written to {path}")
    return df

def load_data(path="data/aqi.csv"):
    if not os.path.exists(path):
        print("Data file not found — generating synthetic data for demo.")
        return generate_synthetic(path)
    # try reading
    df = pd.read_csv(path)
    colmap = detect_columns(df)
    # if datetime column not recognized, try parsing first column
    if colmap["datetime"] is None:
        # try parse first column as datetime
        first = df.columns[0]
        try:
            df[first] = pd.to_datetime(df[first], dayfirst=False, errors="coerce")
            if df[first].notna().sum() > 0:
                colmap["datetime"] = first
        except Exception:
            pass
    # if aqi missing, try uppercase or compute proxy
    if colmap["aqi"] is None:
        # try uppercase columns
        if "AQI" in df.columns:
            colmap["aqi"] = "AQI"
        else:
            print("AQI column not found — computing synthetic AQI proxy from pollutants.")
            # compute proxy if pm25 exists
            pm25_col = pick_column(df, EXPECTED["pm25"])
            pm10_col = pick_column(df, EXPECTED["pm10"])
            no2_col = pick_column(df, EXPECTED["no2"])
            if pm25_col is not None:
                df["aqi"] = 0.5*df[pm25_col].fillna(method="bfill") + \
                            0.2*(df[pm10_col].fillna(method="bfill") if pm10_col else 0) + \
                            0.2*(df[no2_col].fillna(method="bfill") if no2_col else 0)
                colmap["aqi"] = "aqi"
            else:
                raise ValueError("Cannot compute AQI (pm25 missing). Provide a dataset with pollutant columns.")
    # rename columns in dataframe to standardized names for convenience
    rename_map = {}
    for key in EXPECTED.keys():
        if colmap.get(key):
            rename_map[colmap[key]] = key
    df = df.rename(columns=rename_map)
    # ensure required keys exist now
    needed = ["datetime","pm25","pm10","no2","co","temp","humidity","aqi"]
    for k in needed:
        if k not in df.columns:
            # if not present, fill with zeros or reasonable default
            if k in ["pm25","pm10","no2","co","temp","humidity"]:
                df[k] = 0.0
            elif k == "datetime":
                df["datetime"] = pd.date_range("2020-01-01", periods=len(df), freq="h")
            elif k == "aqi":
                df["aqi"] = 0.0
    # parse datetime column if needed
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.sort_values("datetime").reset_index(drop=True)
    return df

def feature_engineer(df):
    df = df.copy()
    # time features
    df["hour"] = df["datetime"].dt.hour.fillna(0).astype(int)
    df["dayofweek"] = df["datetime"].dt.dayofweek.fillna(0).astype(int)
    # lag features: last 1,3,6 hours (use bfill/ffill to fill start)
    for lag in [1,3,6]:
        df[f"pm25_lag{lag}"] = df["pm25"].shift(lag).bfill()
        df[f"pm10_lag{lag}"] = df["pm10"].shift(lag).bfill()
    return df

def prepare_X_y(df, use_fuzzy_features=False, fuzzy_fn=None):
    df = feature_engineer(df)
    feature_cols = ["pm25","pm10","no2","co","temp","humidity","hour","dayofweek",
                    "pm25_lag1","pm25_lag3","pm25_lag6","pm10_lag1","pm10_lag3","pm10_lag6"]
    X = df[feature_cols].values
    if use_fuzzy_features and fuzzy_fn is not None:
        fuzzy_feats = fuzzy_fn(df)  # returns numpy array (n_samples, k)
        if X.shape[0] != fuzzy_feats.shape[0]:
            raise ValueError(f"Feature rows mismatch X:{X.shape[0]} vs fuzzy:{fuzzy_feats.shape[0]}")
        X = np.hstack([X, fuzzy_feats])
    y = df["aqi"].values
    return X, y, df

def get_train_val_test(X, y, test_size=0.2, val_size=0.1):
    total = X.shape[0]
    test_n = int(total * test_size)
    val_n = int(total * val_size)
    train_end = total - (test_n + val_n)
    X_train = X[:train_end]; y_train = y[:train_end]
    X_val = X[train_end:train_end+val_n]; y_val = y[train_end:train_end+val_n]
    X_test = X[train_end+val_n:]; y_test = y[train_end+val_n:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    df = load_data()
    print("Sample rows:")
    print(df.head())
