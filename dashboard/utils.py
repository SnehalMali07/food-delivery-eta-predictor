"""Helper functions for the dashboard (pure pandas/numpy, no Streamlit)."""
import numpy as np
import pandas as pd

# ---- Column names in the cleaned file. Change here if your names differ. ----
TARGET = "Time_taken (min)"
DATE_COL = "Order_Date"
TIME_COL = "Time_Orderd"
WEATHER = "Weather_conditions"
TRAFFIC = "Road_traffic_density"
VEHICLE = "Type_of_vehicle"
R_LAT, R_LON = "Restaurant_latitude", "Restaurant_longitude"
D_LAT, D_LON = "Delivery_location_latitude", "Delivery_location_longitude"

# Lunch and dinner peaks from the project document. Must match M2's definition.
RUSH_HOURS = [12, 13, 14, 19, 20, 21, 22]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two lat/lon points (works on arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def time_features(hour):
    """hour_sin, hour_cos and rush flag for one hour (0-23)."""
    return {
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "is_rush_hour": int(hour in RUSH_HOURS),
    }


def parse_dates(series):
    """Parse dates saved as YYYY-MM-DD (cleaned file) or DD-MM-YYYY (raw file).

    Do NOT use dayfirst=True on YYYY-MM-DD text: it swaps month and day.
    """
    s = series.astype(str).str.strip()
    iso = pd.to_datetime(s.str[:10], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d-%m-%Y", errors="coerce")
    return iso.fillna(dmy)


def prepare_data(df):
    """Add order_hour, day_of_week, distance_km (if missing) and a 0/1 is_rush_hour."""
    df = df.copy()
    if "order_hour" not in df.columns:
        t = pd.to_datetime(df[TIME_COL], format="%H:%M", errors="coerce")
        df["order_hour"] = t.dt.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = parse_dates(df[DATE_COL]).dt.day_name()
    if "distance_km" not in df.columns:
        df["distance_km"] = haversine_km(df[R_LAT], df[R_LON], df[D_LAT], df[D_LON])
    # Always rebuild the flag as 0/1 (the EDA notebook stores it as text).
    df["is_rush_hour"] = df["order_hour"].isin(RUSH_HOURS).astype(int)
    df = df.dropna(subset=[TARGET, "order_hour", "day_of_week"])
    df["order_hour"] = df["order_hour"].astype(int)
    return df


def build_input_row(inputs, expected_columns=None):
    """Turn calculator inputs into a one-row DataFrame for the model.

    inputs: dict with raw values (distance_km, order_hour, weather, ...).
    expected_columns: list of column names the model was trained on (in order).
    """
    row = dict(inputs)
    row.update(time_features(row["order_hour"]))
    df = pd.DataFrame([row])
    if expected_columns is not None:
        missing = [c for c in expected_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Model expects columns the calculator does not provide: {missing}")
        df = df[list(expected_columns)]
    return df
