# fuzzy.py
import numpy as np

def tri_mf(x, a, b, c):
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x, dtype=float)
    left = (x >= a) & (x <= b)
    right = (x > b) & (x <= c)
    if b != a:
        y[left] = (x[left] - a) / (b - a)
    else:
        y[left] = 1.0
    if c != b:
        y[right] = (c - x[right]) / (c - b)
    return np.clip(y, 0, 1)

def trape_mf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x, dtype=float)
    left = (x >= a) & (x <= b)
    mid = (x > b) & (x <= c)
    right = (x > c) & (x <= d)
    if b != a:
        y[left] = (x[left] - a) / (b - a)
    else:
        y[left] = 1.0
    y[mid] = 1.0
    if d != c:
        y[right] = (d - x[right]) / (d - c)
    return np.clip(y, 0, 1)

def build_memberships_for_df(df):
    n = len(df)
    feats = []
    pm = df["pm25"].values
    feats.append(tri_mf(pm, 0, 12, 35))
    feats.append(tri_mf(pm, 12, 35, 55))
    feats.append(tri_mf(pm, 35, 100, 300))

    p10 = df["pm10"].values
    feats.append(tri_mf(p10, 0, 20, 50))
    feats.append(tri_mf(p10, 20, 50, 100))
    feats.append(tri_mf(p10, 50, 150, 500))

    no2 = df["no2"].values
    feats.append(tri_mf(no2, 0, 40, 80))
    feats.append(tri_mf(no2, 40, 100, 200))
    feats.append(tri_mf(no2, 100, 200, 400))

    co = df["co"].values
    feats.append(tri_mf(co, 0, 1, 3))
    feats.append(tri_mf(co, 1, 3, 6))
    feats.append(tri_mf(co, 3, 6, 12))

    M = np.column_stack(feats)
    print(f"[DEBUG fuzzy] shape {M.shape}")
    return M

def df_fuzzy_wrapper(df):
    return build_memberships_for_df(df)

if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({
        "pm25":[10,30,80], "pm10":[12,40,120], "no2":[20,80,150], "co":[0.5,2,5]
    })
    print(build_memberships_for_df(df))
