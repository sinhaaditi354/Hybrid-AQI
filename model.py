# model.py
import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from preprocess import load_data, prepare_X_y, feature_engineer
from fuzzy import df_fuzzy_wrapper
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

MODEL_PATH = "models/aqi_model.keras"
SCALER_PATH = "models/scaler.save"

def build_model(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="linear")
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model

def prepare_with_fuzzy(path="data/aqi.csv"):
    df = load_data(path)
    fuzzy_feats = df_fuzzy_wrapper(df)  # (n, k)
    X_base, y, df2 = prepare_X_y(df, use_fuzzy_features=False)
    if X_base.shape[0] != fuzzy_feats.shape[0]:
        raise ValueError(f"Row mismatch: X={X_base.shape}, fuzzy={fuzzy_feats.shape}")
    X_full = np.hstack([X_base, fuzzy_feats])
    total = X_full.shape[0]
    test_size = int(0.2 * total)
    val_size = int(0.1 * total)
    train_end = total - (test_size + val_size)
    X_train = X_full[:train_end]; y_train = y[:train_end]
    X_val = X_full[train_end:train_end+val_size]; y_val = y[train_end:train_end+val_size]
    X_test = X_full[train_end+val_size:]; y_test = y[train_end+val_size:]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler

def train(path="data/aqi.csv", epochs=30, batch_size=64):
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = prepare_with_fuzzy(path)
    model = build_model(X_train.shape[1])
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=batch_size, verbose=2)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH, save_format="keras")

    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}")
    preds = model.predict(X_test).flatten()
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    print(f"Test RMSE: {rmse:.3f}, MAE: {mae:.3f}")
    plt.figure(figsize=(10,4))
    plt.plot(y_test[:200], label="actual")
    plt.plot(preds[:200], label="pred")
    plt.legend()
    plt.title("Sample actual vs predicted (first 200 test points)")
    plt.savefig("models/pred_vs_actual.png")
    print("Saved sample plot to models/pred_vs_actual.png")
    return model, scaler

def load_and_predict(sample_dict):
    import pandas as pd
    import numpy as np
    from tensorflow.keras.models import load_model
    import joblib

    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Model or scaler not found. Run model.train() first.")

    # Load scaler + model safely (compile=False to avoid legacy warning)
    scaler = joblib.load(SCALER_PATH)
    model = load_model(MODEL_PATH, compile=False)

    # Build dataframe for a single sample
    df = pd.DataFrame([sample_dict])

    # Generate realistic lag variations to make input more dynamic
    for lag in [1, 3, 6]:
        if "pm25" in df.columns:
            df[f"pm25_lag{lag}"] = df["pm25"] * (1 + np.random.uniform(-0.05, 0.05))
        if "pm10" in df.columns:
            df[f"pm10_lag{lag}"] = df["pm10"] * (1 + np.random.uniform(-0.05, 0.05))

    # Prepare base and fuzzy features
    fuzzy = df_fuzzy_wrapper(df)
    base_cols = ["pm25","pm10","no2","co","temp","humidity","hour","dayofweek",
                 "pm25_lag1","pm25_lag3","pm25_lag6","pm10_lag1","pm10_lag3","pm10_lag6"]
    Xbase = df[base_cols].values
    Xfull = np.hstack([Xbase, fuzzy])

    # Scale with training scaler
    Xs = scaler.transform(Xfull)

    # Predict
    pred = float(model.predict(Xs).flatten()[0])

    # Debug output to verify change
    print(f"\n[DEBUG] Input sample: pm25={sample_dict.get('pm25')}, pm10={sample_dict.get('pm10')}, no2={sample_dict.get('no2')}, co={sample_dict.get('co')}")
    print(f"[DEBUG] Predicted AQI: {pred:.2f}\n")

    return pred


if __name__ == "__main__":
    # Train when this script is run directly
    train()
